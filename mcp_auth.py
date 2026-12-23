"""Delegated OAuth 2.1 + PKCE (S256) & PAT auth layer for external MCP agents.

Implements:
- RFC 9728 Protected Resource Metadata: GET /.well-known/oauth-protected-resource/mcp
- RFC 8414 Authorization Server Metadata: GET /.well-known/oauth-authorization-server
- RFC 9207 Authorization Response `iss` parameter
- Dynamic Client Registration (DCR): POST /oauth/register
- Safe SSRF-checked HTTPS CIMD client metadata resolution
- Self-contained XSS-safe HTML login + consent page: GET/POST /oauth/authorize
- Audience-bound token exchange & rotating refresh tokens: POST /oauth/token
- Token revocation: POST /oauth/revoke
- Customer Connected Agents API:
    GET    /api/agents/grants
    POST   /api/agents/pat
    PATCH  /api/agents/grants/{grant_id}
    DELETE /api/agents/grants/{grant_id}
- Over-cap customer approval endpoint:
    GET    /approve-agent-order/{approval_token}
    POST   /approve-agent-order/{approval_token}
- Single bearer verifier: verify_mcp_bearer_token()
- Redacted audit logging (agent_audit_log) & per-grant rate limiting
"""

from __future__ import annotations

import base64
import hashlib
import html as html_lib
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlencode, urlparse
from uuid import UUID

import httpx2
import jwt
from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from auth import (
    AuthError,
    UserProfile,
    authenticate_bearer_token,
    extract_bearer_token,
    fetch_user_profile,
    hash_token,
    verify_password,
)
from db import get_connection

MCP_SCOPES_SUPPORTED: tuple[str, ...] = (
    "catalog:read",
    "profile:read",
    "cart:write",
    "schedules:write",
    "orders:write",
)
_SUPPORTED_SCOPE_SET = frozenset(MCP_SCOPES_SUPPORTED)

DEFAULT_MAX_ORDER_AMOUNT = Decimal("1000.00")
ACCESS_TOKEN_TTL_SECONDS = 3600  # 1 hour
AUTH_CODE_TTL_SECONDS = 300  # 5 minutes
REFRESH_TOKEN_TTL_DAYS = 30
QUOTE_TOKEN_TTL_SECONDS = 600  # 10 minutes
APPROVAL_TOKEN_TTL_SECONDS = 900  # 15 minutes

_PAT_PREFIX = "twg_pat_"
_ACCESS_PREFIX = "twg_at_"
_REFRESH_PREFIX = "twg_rt_"
_CODE_PREFIX = "twg_code_"
_SECRET_KEY_RE = re.compile(r"(?i)(token|secret|password|authorization|key|quote|approval|code_verifier)")

# Per-grant sliding-window rate limits (60s window)
_rate_lock = threading.Lock()
_rate_buckets: dict[tuple[str, str], deque[float]] = {}
_READ_LIMIT_PER_MIN = 120
_WRITE_LIMIT_PER_MIN = 30
_RATE_WINDOW_SECONDS = 60.0

_ephemeral_jwt_secret = secrets.token_urlsafe(32)


def _get_jwt_secret() -> str:
    return os.getenv("TWIGGY_JWT_SECRET") or os.getenv("MCP_QUOTE_SECRET") or _ephemeral_jwt_secret


def get_public_base_url(request: Request | None = None) -> str:
    env_base = os.getenv("TWIGGY_PUBLIC_BASE_URL")
    if env_base and env_base.strip():
        return env_base.strip().rstrip("/")
    if request is not None:
        return str(request.base_url).rstrip("/")
    return "http://127.0.0.1:8000"


def get_canonical_mcp_resource(request: Request | None = None) -> str:
    return f"{get_public_base_url(request)}/mcp"


def get_resource_metadata_url(request: Request | None = None) -> str:
    return f"{get_public_base_url(request)}/.well-known/oauth-protected-resource/mcp"


MCP_AUTH_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS oauth_clients (
    client_id          TEXT PRIMARY KEY,
    client_name        TEXT NOT NULL,
    redirect_uris      JSONB NOT NULL DEFAULT '[]'::jsonb,
    registration_type  TEXT NOT NULL CHECK (registration_type IN ('cimd', 'dcr', 'static')),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS oauth_auth_codes (
    code_hash              TEXT PRIMARY KEY,
    client_id              TEXT NOT NULL REFERENCES oauth_clients(client_id) ON DELETE CASCADE,
    user_id                UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    redirect_uri           TEXT NOT NULL,
    scopes                 TEXT[] NOT NULL DEFAULT '{}',
    code_challenge         TEXT NOT NULL,
    code_challenge_method  TEXT NOT NULL CHECK (code_challenge_method = 'S256'),
    resource               TEXT NOT NULL,
    max_order_amount       NUMERIC(10, 2) CHECK (max_order_amount IS NULL OR max_order_amount > 0),
    expires_at             TIMESTAMPTZ NOT NULL,
    used_at                TIMESTAMPTZ,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_grants (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id             UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    client_id           TEXT NOT NULL,
    client_name         TEXT NOT NULL,
    grant_type          TEXT NOT NULL CHECK (grant_type IN ('oauth', 'pat')),
    token_hash          TEXT NOT NULL UNIQUE,
    refresh_token_hash  TEXT UNIQUE,
    scopes              TEXT[] NOT NULL DEFAULT '{}',
    resource            TEXT NOT NULL,
    max_order_amount    NUMERIC(10, 2) CHECK (max_order_amount IS NULL OR max_order_amount > 0),
    expires_at          TIMESTAMPTZ,
    revoked_at          TIMESTAMPTZ,
    last_used_at        TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_agent_grants_user_created
    ON agent_grants (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS agent_audit_log (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    grant_id           UUID REFERENCES agent_grants(id) ON DELETE SET NULL,
    client_id          TEXT NOT NULL,
    user_id            UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    tool_name          TEXT NOT NULL,
    arguments_summary  JSONB NOT NULL DEFAULT '{}'::jsonb,
    status             TEXT NOT NULL CHECK (status IN ('ok', 'denied', 'error')),
    order_id           UUID,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_agent_audit_log_user_created
    ON agent_audit_log (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS mcp_order_quotes (
    token_hash       TEXT PRIMARY KEY,
    user_id          UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    grant_id         UUID REFERENCES agent_grants(id) ON DELETE SET NULL,
    cart_id          UUID NOT NULL REFERENCES carts(id) ON DELETE RESTRICT,
    cart_version     INTEGER NOT NULL,
    cart_hash        TEXT NOT NULL,
    restaurant_id    TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    items_snapshot   JSONB NOT NULL,
    subtotal         NUMERIC(10, 2) NOT NULL CHECK (subtotal >= 0),
    delivery_fee     NUMERIC(10, 2) NOT NULL DEFAULT 0 CHECK (delivery_fee >= 0),
    total_amount     NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    delivery_address TEXT,
    eta_minutes      SMALLINT,
    expires_at       TIMESTAMPTZ NOT NULL,
    consumed_at      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS mcp_order_approvals (
    token_hash       TEXT PRIMARY KEY,
    user_id          UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    grant_id         UUID REFERENCES agent_grants(id) ON DELETE SET NULL,
    client_name      TEXT NOT NULL,
    quote_token_hash TEXT NOT NULL REFERENCES mcp_order_quotes(token_hash) ON DELETE RESTRICT,
    total_amount     NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    max_order_amount NUMERIC(10, 2) NOT NULL CHECK (max_order_amount > 0),
    status           TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'expired')),
    order_id         UUID,
    expires_at       TIMESTAMPTZ NOT NULL,
    resolved_at      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def ensure_mcp_auth_tables() -> None:
    """Create delegated OAuth/PAT/audit/quote/approval tables idempotently."""
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(MCP_AUTH_TABLES_SQL)


# ---------------------------------------------------------------------------
# Principal, errors, PKCE, scope & SSRF helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentPrincipal:
    user_id: UUID
    client_id: str
    client_name: str
    grant_id: UUID
    grant_type: str  # 'oauth' | 'pat'
    scopes: frozenset[str]
    max_order_amount: Decimal | None
    resource: str
    user: UserProfile | None = None


class MCPAuthError(Exception):
    """Structured 401/403 error carrying WWW-Authenticate header metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 401,
        error_code: str = "invalid_token",
        required_scope: str | None = None,
        resource_metadata_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.required_scope = required_scope
        self.resource_metadata_url = resource_metadata_url

    def www_authenticate_header(self, default_metadata_url: str) -> str:
        rm = self.resource_metadata_url or default_metadata_url
        parts = [f'resource_metadata="{rm}"']
        if self.error_code:
            parts.append(f'error="{self.error_code}"')
        if self.required_scope:
            parts.append(f'scope="{self.required_scope}"')
        return "Bearer " + ", ".join(parts)


def is_delegated_agent_token(raw_token: str | None) -> bool:
    if not isinstance(raw_token, str):
        return False
    t = raw_token.strip()
    return t.startswith(_PAT_PREFIX) or t.startswith(_ACCESS_PREFIX)


def compute_s256_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def verify_pkce_s256(code_verifier: str, code_challenge: str) -> bool:
    if not code_verifier or len(code_verifier) < 43 or len(code_verifier) > 128:
        return False
    if not re.fullmatch(r"[A-Za-z0-9\-._~]+", code_verifier):
        return False
    computed = compute_s256_challenge(code_verifier)
    return secrets.compare_digest(computed, code_challenge)


def parse_scopes(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return []
    tokens = raw.split() if isinstance(raw, str) else list(raw)
    cleaned: list[str] = []
    for tok in tokens:
        s = str(tok).strip()
        if s and s in _SUPPORTED_SCOPE_SET and s not in cleaned:
            cleaned.append(s)
    return cleaned


def _parse_optional_amount(raw: Any) -> Decimal | None:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = Decimal(str(raw).strip())
    except InvalidOperation as exc:
        raise ValueError("max_order_amount must be a valid decimal number.") from exc
    if not val.is_finite() or val <= 0 or val > Decimal("9999999.99"):
        raise ValueError("max_order_amount must be between 0.01 and 9999999.99.")
    return val.quantize(Decimal("0.01"))


def _normalize_resource_url(resource: str | None) -> str:
    if not resource:
        return ""
    return resource.strip().rstrip("/")


def is_safe_public_https_url(url: str) -> bool:
    """Block SSRF against private/loopback/link-local/metadata IPs for CIMD fetches."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return False
    try:
        addr_info = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    for info in addr_info:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


def _validate_redirect_uri(uri: str) -> bool:
    try:
        p = urlparse(uri)
    except Exception:
        return False
    if p.scheme == "https" and p.hostname:
        return True
    if p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost", "[::1]"):
        return True
    return False


def resolve_oauth_client(client_id: str) -> dict[str, Any]:
    """Resolve DCR/static client from DB, or safely fetch an HTTPS CIMD document."""
    cid = (client_id or "").strip()
    if not cid:
        raise HTTPException(status_code=400, detail="Missing client_id.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT client_id, client_name, redirect_uris, registration_type
                FROM oauth_clients
                WHERE client_id = %s
                """,
                (cid,),
            )
            row = cur.fetchone()
    if row is not None:
        uris = row[2] if isinstance(row[2], list) else json.loads(row[2] or "[]")
        return {
            "client_id": str(row[0]),
            "client_name": str(row[1]),
            "redirect_uris": [str(u) for u in uris],
            "registration_type": str(row[3]),
        }

    # CIMD fallback: client_id must be a safe public HTTPS URL
    if cid.startswith("https://"):
        if not is_safe_public_https_url(cid):
            raise HTTPException(status_code=400, detail="CIMD client_id URL is not allowed.")
        try:
            with httpx2.Client(timeout=5.0, follow_redirects=False) as client:
                resp = client.get(cid, headers={"Accept": "application/json"})
                if resp.status_code != 200 or len(resp.content) > 65536:
                    raise HTTPException(status_code=400, detail="Failed to fetch CIMD client metadata.")
                meta = resp.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid CIMD client metadata.") from exc
        if not isinstance(meta, dict) or meta.get("client_id") != cid:
            raise HTTPException(status_code=400, detail="CIMD client_id mismatch.")
        raw_uris = meta.get("redirect_uris")
        if not isinstance(raw_uris, list) or not raw_uris or not all(isinstance(u, str) and _validate_redirect_uri(u) for u in raw_uris):
            raise HTTPException(status_code=400, detail="CIMD redirect_uris invalid.")
        cname = str(meta.get("client_name") or cid)[:120]
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO oauth_clients (client_id, client_name, redirect_uris, registration_type)
                        VALUES (%s, %s, %s::jsonb, 'cimd')
                        ON CONFLICT (client_id) DO UPDATE SET
                            client_name = EXCLUDED.client_name,
                            redirect_uris = EXCLUDED.redirect_uris
                        """,
                        (cid, cname, json.dumps(raw_uris)),
                    )
        return {
            "client_id": cid,
            "client_name": cname,
            "redirect_uris": list(raw_uris),
            "registration_type": "cimd",
        }

    raise HTTPException(status_code=400, detail="Unknown client_id.")


# ---------------------------------------------------------------------------
# Audit logging, sanitization & per-grant rate limiting
# ---------------------------------------------------------------------------

def sanitize_args_summary(args: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in args.items():
        ks = str(k)
        if _SECRET_KEY_RE.search(ks):
            out[ks] = "[redacted]"
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[ks] = v[:120] if isinstance(v, str) else v
        elif isinstance(v, list):
            out[ks] = v[:10]
        elif isinstance(v, dict):
            out[ks] = sanitize_args_summary(v)
        else:
            out[ks] = str(v)[:120]
    return out


def record_agent_audit(
    principal: AgentPrincipal,
    tool_name: str,
    args: dict[str, Any] | None,
    status_label: str,
    *,
    order_id: str | UUID | None = None,
) -> None:
    """Persist an audit row and update agent_grants.last_used_at (best-effort safe)."""
    oid_val = None
    if order_id is not None:
        try:
            oid_val = UUID(str(order_id))
        except ValueError:
            oid_val = None
    safe_args = sanitize_args_summary(args)
    try:
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO agent_audit_log (
                            grant_id, client_id, user_id, tool_name, arguments_summary, status, order_id
                        ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s)
                        """,
                        (
                            principal.grant_id,
                            principal.client_id,
                            principal.user_id,
                            tool_name,
                            json.dumps(safe_args, default=str),
                            status_label if status_label in ("ok", "denied", "error") else "error",
                            oid_val,
                        ),
                    )
                    cur.execute(
                        "UPDATE agent_grants SET last_used_at = now() WHERE id = %s",
                        (principal.grant_id,),
                    )
    except Exception:
        pass


def check_grant_rate_limit(grant_id: UUID | str, *, is_write: bool) -> None:
    limit = _WRITE_LIMIT_PER_MIN if is_write else _READ_LIMIT_PER_MIN
    bucket_key = (str(grant_id), "write" if is_write else "read")
    now = time.monotonic()
    cutoff = now - _RATE_WINDOW_SECONDS
    with _rate_lock:
        q = _rate_buckets.setdefault(bucket_key, deque())
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= limit:
            raise MCPAuthError(
                f"Rate limit exceeded ({limit}/min for {'write' if is_write else 'read'} tools).",
                status_code=429,
                error_code="rate_limited",
            )
        q.append(now)


def reset_grant_rate_limits() -> None:
    with _rate_lock:
        _rate_buckets.clear()


# ---------------------------------------------------------------------------
# Single Bearer Verification Entry Point
# ---------------------------------------------------------------------------

def verify_mcp_bearer_token(
    raw_token: str | None,
    *,
    expected_resource: str | None = None,
    required_scope: str | None = None,
    resource_metadata_url: str | None = None,
) -> AgentPrincipal:
    """Verify an OAuth access token or PAT against DB hash, expiry, revocation, audience, and scope."""
    rm_url = resource_metadata_url or get_resource_metadata_url()
    if not isinstance(raw_token, str) or not raw_token.strip():
        raise MCPAuthError(
            "Missing bearer token.",
            status_code=401,
            error_code="invalid_token",
            required_scope=required_scope,
            resource_metadata_url=rm_url,
        )
    token = raw_token.strip()
    digest = hash_token(token)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, user_id, client_id, client_name, grant_type,
                       scopes, resource, max_order_amount, expires_at, revoked_at
                FROM agent_grants
                WHERE token_hash = %s
                """,
                (digest,),
            )
            row = cur.fetchone()
            if row is None:
                raise MCPAuthError(
                    "Invalid or unknown agent token.",
                    status_code=401,
                    error_code="invalid_token",
                    resource_metadata_url=rm_url,
                )
            (
                gid, uid, cid, cname, gtype,
                scopes_raw, resource, max_amt, expires_at, revoked_at,
            ) = row
            if revoked_at is not None:
                raise MCPAuthError(
                    "Agent token has been revoked.",
                    status_code=401,
                    error_code="invalid_token",
                    resource_metadata_url=rm_url,
                )
            if expires_at is not None:
                exp_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
                if exp_utc <= datetime.now(timezone.utc):
                    raise MCPAuthError(
                        "Agent token has expired.",
                        status_code=401,
                        error_code="invalid_token",
                        resource_metadata_url=rm_url,
                    )
            if expected_resource:
                want = _normalize_resource_url(expected_resource)
                got = _normalize_resource_url(str(resource or ""))
                if want and got and want != got:
                    raise MCPAuthError(
                        "Token audience/resource does not match this MCP endpoint.",
                        status_code=401,
                        error_code="invalid_token",
                        resource_metadata_url=rm_url,
                    )
            scopes = frozenset(str(s) for s in (scopes_raw or []))
            if required_scope and required_scope not in scopes:
                raise MCPAuthError(
                    f"Insufficient scope; '{required_scope}' is required.",
                    status_code=403,
                    error_code="insufficient_scope",
                    required_scope=required_scope,
                    resource_metadata_url=rm_url,
                )
            user_profile = fetch_user_profile(conn, uid)

    return AgentPrincipal(
        user_id=uid,
        client_id=str(cid),
        client_name=str(cname),
        grant_id=gid,
        grant_type=str(gtype),
        scopes=scopes,
        max_order_amount=Decimal(str(max_amt)).quantize(Decimal("0.01")) if max_amt is not None else None,
        resource=str(resource),
        user=user_profile,
    )


# ---------------------------------------------------------------------------
# Signed single-use quote_token & over-cap approval helpers (Task 3 foundation)
# ---------------------------------------------------------------------------

def create_order_quote(
    principal: AgentPrincipal,
    *,
    cart_id: UUID,
    cart_version: int,
    cart_hash: str,
    restaurant_id: str,
    items_snapshot: list[dict[str, Any]],
    subtotal: Decimal,
    delivery_fee: Decimal,
    total_amount: Decimal,
    delivery_address: str | None,
    eta_minutes: int | None,
) -> tuple[str, datetime]:
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=QUOTE_TOKEN_TTL_SECONDS)
    nonce = secrets.token_urlsafe(24)
    raw_token = jwt.encode(
        {
            "sub": str(principal.user_id),
            "gid": str(principal.grant_id),
            "ch": cart_hash,
            "tot": str(total_amount),
            "jti": nonce,
            "exp": int(expires_at.timestamp()),
        },
        _get_jwt_secret(),
        algorithm="HS256",
    )
    digest = hash_token(raw_token)
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO mcp_order_quotes (
                        token_hash, user_id, grant_id, cart_id, cart_version, cart_hash,
                        restaurant_id, items_snapshot, subtotal, delivery_fee, total_amount,
                        delivery_address, eta_minutes, expires_at
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s, %s::jsonb, %s, %s, %s,
                        %s, %s, %s
                    )
                    """,
                    (
                        digest, principal.user_id, principal.grant_id, cart_id,
                        int(cart_version), cart_hash, restaurant_id,
                        json.dumps(items_snapshot, default=str),
                        subtotal, delivery_fee, total_amount,
                        delivery_address, eta_minutes, expires_at,
                    ),
                )
    return raw_token, expires_at


def create_over_cap_approval(
    principal: AgentPrincipal,
    quote_token_hash: str,
    total_amount: Decimal,
    max_order_amount: Decimal,
    base_url: str,
) -> dict[str, Any]:
    raw_token = "twg_appr_" + secrets.token_urlsafe(24)
    digest = hash_token(raw_token)
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=APPROVAL_TOKEN_TTL_SECONDS)
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO mcp_order_approvals (
                        token_hash, user_id, grant_id, client_name, quote_token_hash,
                        total_amount, max_order_amount, status, expires_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending', %s)
                    """,
                    (
                        digest, principal.user_id, principal.grant_id, principal.client_name,
                        quote_token_hash, total_amount, max_order_amount, expires_at,
                    ),
                )
    approval_url = f"{base_url.rstrip('/')}/approve-agent-order/{raw_token}"
    return {
        "approval_token": raw_token,
        "approval_url": approval_url,
        "expires_at": expires_at.isoformat(),
    }


def _render_consent_html(
    *,
    client_id: str,
    client_name: str,
    redirect_uri: str,
    scope: str,
    state: str,
    code_challenge: str,
    code_challenge_method: str,
    resource: str,
    error_msg: str = "",
) -> str:
    esc = html_lib.escape
    scopes = parse_scopes(scope) or list(MCP_SCOPES_SUPPORTED)
    scope_items = "".join(
        f"<li><label><input type='checkbox' name='scopes' value='{esc(s)}' checked> {esc(s)}</label></li>"
        for s in scopes
    )
    err_html = f"<div class='err'>{esc(error_msg)}</div>" if error_msg else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Authorize Agent — Twiggy</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#faf8f5;color:#1c1613;display:grid;place-items:center;min-height:100vh;margin:0;padding:16px}}
.card{{background:#fff;border:1px solid #e6ddd4;border-radius:14px;max-width:440px;width:100%;padding:24px;box-shadow:0 12px 32px rgba(28,22,19,.08)}}
h1{{margin:0 0 6px;font-size:20px}}
.sub{{color:#655951;font-size:13.5px;margin:0 0 14px}}
ul{{list-style:none;padding:0;margin:8px 0 14px;display:flex;flex-direction:column;gap:6px}}
li{{background:#f4efe9;padding:8px 10px;border-radius:8px;font-size:13px}}
label.f{{display:block;font-size:12.5px;font-weight:600;color:#655951;margin-bottom:4px}}
input[type=email],input[type=password],input[type=number]{{width:100%;box-sizing:border-box;padding:9px 11px;border:1px solid #e6ddd4;border-radius:9px;margin-bottom:10px;font-size:14px}}
.err{{background:#fee2e2;color:#b91c1c;padding:9px 11px;border-radius:8px;font-size:13px;margin-bottom:12px}}
.btns{{display:flex;gap:8px;margin-top:8px}}
button{{flex:1;padding:10px;border-radius:9px;border:1px solid transparent;font-weight:700;cursor:pointer;font-size:14px}}
.ok{{background:#e85a19;color:#fff}}
.no{{background:#fff;border-color:#e6ddd4;color:#1c1613}}
</style>
</head>
<body>
<div class="card">
<h1>Connect AI Agent to Twiggy</h1>
<p class="sub"><strong>{esc(client_name)}</strong> is requesting delegated access to your Twiggy account.</p>
{err_html}
<form method="post" action="/oauth/authorize">
<input type="hidden" name="client_id" value="{esc(client_id)}">
<input type="hidden" name="redirect_uri" value="{esc(redirect_uri)}">
<input type="hidden" name="state" value="{esc(state)}">
<input type="hidden" name="code_challenge" value="{esc(code_challenge)}">
<input type="hidden" name="code_challenge_method" value="{esc(code_challenge_method)}">
<input type="hidden" name="resource" value="{esc(resource)}">
<label class="f">Requested permissions</label>
<ul>{scope_items}</ul>
<label class="f" for="max_amt">Per-order spend cap (Rs, optional)</label>
<input id="max_amt" name="max_order_amount" type="number" step="0.01" min="1" value="1000">
<label class="f" for="email">Twiggy email</label>
<input id="email" name="email" type="email" required autocomplete="email">
<label class="f" for="pw">Password</label>
<input id="pw" name="password" type="password" required autocomplete="current-password">
<div class="btns">
<button class="no" type="submit" name="decision" value="deny">Deny</button>
<button class="ok" type="submit" name="decision" value="approve">Approve</button>
</div>
</form>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# FastAPI Routes
# ---------------------------------------------------------------------------

class DCRRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    client_name: str = Field(default="External MCP Agent", min_length=1, max_length=120)
    redirect_uris: list[str] = Field(min_length=1, max_length=10)

    @field_validator("redirect_uris")
    @classmethod
    def _val_uris(cls, v: list[str]) -> list[str]:
        for u in v:
            if not _validate_redirect_uri(u):
                raise ValueError(f"Invalid redirect_uri: {u}")
        return v


class CreatePATRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_name: str = Field(default="Local stdio Agent", min_length=1, max_length=120)
    scopes: list[str] = Field(default_factory=lambda: list(MCP_SCOPES_SUPPORTED))
    max_order_amount: Any = DEFAULT_MAX_ORDER_AMOUNT
    expires_in_days: int = Field(default=30, ge=1, le=365)


class UpdateGrantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scopes: list[str] | None = None
    max_order_amount: Any = None


def register_mcp_auth_routes(get_current_user_dep: Any) -> APIRouter:
    router = APIRouter(tags=["mcp-auth"])

    # --- RFC 9728 Protected Resource Metadata ---
    @router.get("/.well-known/oauth-protected-resource/mcp")
    def oauth_protected_resource(request: Request) -> JSONResponse:
        base = get_public_base_url(request)
        return JSONResponse(
            {
                "resource": f"{base}/mcp",
                "authorization_servers": [base],
                "scopes_supported": list(MCP_SCOPES_SUPPORTED),
                "bearer_methods_supported": ["header"],
            }
        )

    # --- RFC 8414 Authorization Server Metadata ---
    @router.get("/.well-known/oauth-authorization-server")
    def oauth_authorization_server(request: Request) -> JSONResponse:
        base = get_public_base_url(request)
        return JSONResponse(
            {
                "issuer": base,
                "authorization_endpoint": f"{base}/oauth/authorize",
                "token_endpoint": f"{base}/oauth/token",
                "registration_endpoint": f"{base}/oauth/register",
                "revocation_endpoint": f"{base}/oauth/revoke",
                "scopes_supported": list(MCP_SCOPES_SUPPORTED),
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "code_challenge_methods_supported": ["S256"],
                "token_endpoint_auth_methods_supported": ["none"],
                "client_id_metadata_document_supported": True,
                "authorization_response_iss_parameter_supported": True,
            }
        )

    # --- Dynamic Client Registration (DCR) ---
    @router.post("/oauth/register", status_code=201)
    def oauth_register(payload: DCRRegisterRequest) -> JSONResponse:
        client_id = "dcr_" + secrets.token_urlsafe(16)
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO oauth_clients (client_id, client_name, redirect_uris, registration_type)
                        VALUES (%s, %s, %s::jsonb, 'dcr')
                        """,
                        (client_id, payload.client_name.strip(), json.dumps(payload.redirect_uris)),
                    )
        return JSONResponse(
            status_code=201,
            content={
                "client_id": client_id,
                "client_name": payload.client_name.strip(),
                "redirect_uris": payload.redirect_uris,
                "token_endpoint_auth_method": "none",
            },
        )

    # --- OAuth 2.1 + PKCE Authorization Endpoint ---
    @router.get("/oauth/authorize", response_class=HTMLResponse)
    def oauth_authorize_get(
        request: Request,
        client_id: str,
        redirect_uri: str,
        response_type: str = "code",
        scope: str = " ".join(MCP_SCOPES_SUPPORTED),
        state: str = "",
        code_challenge: str = "",
        code_challenge_method: str = "S256",
        resource: str = "",
    ) -> HTMLResponse:
        if response_type != "code":
            raise HTTPException(status_code=400, detail="Only response_type=code is supported.")
        if code_challenge_method != "S256" or not code_challenge:
            raise HTTPException(status_code=400, detail="PKCE S256 code_challenge is required.")
        client = resolve_oauth_client(client_id)
        if redirect_uri not in client["redirect_uris"]:
            raise HTTPException(status_code=400, detail="Invalid redirect_uri for client.")
        res_url = _normalize_resource_url(resource) or get_canonical_mcp_resource(request)
        if res_url != _normalize_resource_url(get_canonical_mcp_resource(request)):
            raise HTTPException(status_code=400, detail="Invalid resource parameter.")
        html = _render_consent_html(
            client_id=client["client_id"],
            client_name=client["client_name"],
            redirect_uri=redirect_uri,
            scope=scope,
            state=state,
            code_challenge=code_challenge,
            code_challenge_method="S256",
            resource=res_url,
        )
        return HTMLResponse(html)

    @router.post("/oauth/authorize")
    async def oauth_authorize_post(request: Request):
        form = await request.form()
        client_id = str(form.get("client_id") or "")
        redirect_uri = str(form.get("redirect_uri") or "")
        state = str(form.get("state") or "")
        code_challenge = str(form.get("code_challenge") or "")
        code_challenge_method = str(form.get("code_challenge_method") or "S256")
        resource = _normalize_resource_url(str(form.get("resource") or "")) or get_canonical_mcp_resource(request)
        decision = str(form.get("decision") or "deny")
        email = str(form.get("email") or "").strip().lower()
        password = str(form.get("password") or "")
        raw_scopes = form.getlist("scopes") if hasattr(form, "getlist") else []
        chosen_scopes = parse_scopes([str(s) for s in raw_scopes])
        base = get_public_base_url(request)

        client = resolve_oauth_client(client_id)
        if redirect_uri not in client["redirect_uris"]:
            raise HTTPException(status_code=400, detail="Invalid redirect_uri.")
        if code_challenge_method != "S256" or not code_challenge:
            raise HTTPException(status_code=400, detail="PKCE S256 required.")
        if resource != _normalize_resource_url(get_canonical_mcp_resource(request)):
            raise HTTPException(status_code=400, detail="Invalid resource parameter.")

        if decision != "approve":
            qs = urlencode({"error": "access_denied", "state": state, "iss": base})
            return RedirectResponse(f"{redirect_uri}?{qs}", status_code=302)

        try:
            max_amt = _parse_optional_amount(form.get("max_order_amount"))
        except ValueError as exc:
            return HTMLResponse(
                _render_consent_html(
                    client_id=client["client_id"],
                    client_name=client["client_name"],
                    redirect_uri=redirect_uri,
                    scope=" ".join(chosen_scopes),
                    state=state,
                    code_challenge=code_challenge,
                    code_challenge_method="S256",
                    resource=resource,
                    error_msg=str(exc),
                ),
                status_code=400,
            )

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, password_hash FROM users WHERE email = %s",
                    (email,),
                )
                urow = cur.fetchone()

        if urow is None or not verify_password(urow[1], password):
            return HTMLResponse(
                _render_consent_html(
                    client_id=client["client_id"],
                    client_name=client["client_name"],
                    redirect_uri=redirect_uri,
                    scope=" ".join(chosen_scopes),
                    state=state,
                    code_challenge=code_challenge,
                    code_challenge_method="S256",
                    resource=resource,
                    error_msg="Invalid Twiggy email or password.",
                ),
                status_code=401,
            )

        user_id = urow[0]
        raw_code = _CODE_PREFIX + secrets.token_urlsafe(24)
        code_hash = hash_token(raw_code)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=AUTH_CODE_TTL_SECONDS)

        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO oauth_auth_codes (
                            code_hash, client_id, user_id, redirect_uri, scopes,
                            code_challenge, code_challenge_method, resource, max_order_amount, expires_at
                        ) VALUES (%s, %s, %s, %s, %s::text[], %s, 'S256', %s, %s, %s)
                        """,
                        (
                            code_hash, client["client_id"], user_id, redirect_uri,
                            chosen_scopes, code_challenge, resource, max_amt, expires_at,
                        ),
                    )

        qs = urlencode({"code": raw_code, "state": state, "iss": base})
        return RedirectResponse(f"{redirect_uri}?{qs}", status_code=302)

    # --- Token Exchange & Refresh Rotation ---
    @router.post("/oauth/token")
    async def oauth_token(request: Request) -> JSONResponse:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            data = await request.json()
        else:
            form = await request.form()
            data = dict(form)

        grant_type = str(data.get("grant_type") or "")
        canonical_res = _normalize_resource_url(get_canonical_mcp_resource(request))

        if grant_type == "authorization_code":
            raw_code = str(data.get("code") or "")
            code_verifier = str(data.get("code_verifier") or "")
            redirect_uri = str(data.get("redirect_uri") or "")
            client_id = str(data.get("client_id") or "")
            req_resource = _normalize_resource_url(str(data.get("resource") or ""))

            if not raw_code or not code_verifier:
                return JSONResponse(status_code=400, content={"error": "invalid_request"})

            code_hash = hash_token(raw_code)
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT c.client_id, cl.client_name, c.user_id, c.redirect_uri, c.scopes,
                                   c.code_challenge, c.resource, c.max_order_amount, c.expires_at, c.used_at
                            FROM oauth_auth_codes c
                            JOIN oauth_clients cl ON cl.client_id = c.client_id
                            WHERE c.code_hash = %s
                            FOR UPDATE OF c
                            """,
                            (code_hash,),
                        )
                        row = cur.fetchone()
                        if row is None:
                            return JSONResponse(status_code=400, content={"error": "invalid_grant"})
                        (
                            db_cid, db_cname, uid, db_ruri, db_scopes,
                            db_challenge, db_res, db_max_amt, expires_at, used_at,
                        ) = row
                        exp_utc = expires_at if expires_at.tzinfo else expires_at.replace(tzinfo=timezone.utc)
                        if used_at is not None or exp_utc <= datetime.now(timezone.utc):
                            return JSONResponse(status_code=400, content={"error": "invalid_grant"})
                        if (client_id and client_id != db_cid) or (redirect_uri and redirect_uri != db_ruri):
                            return JSONResponse(status_code=400, content={"error": "invalid_grant"})
                        if req_resource and req_resource != _normalize_resource_url(db_res):
                            return JSONResponse(status_code=400, content={"error": "invalid_target"})
                        if not verify_pkce_s256(code_verifier, db_challenge):
                            return JSONResponse(status_code=400, content={"error": "invalid_grant", "error_description": "PKCE verification failed"})

                        cur.execute(
                            "UPDATE oauth_auth_codes SET used_at = now() WHERE code_hash = %s",
                            (code_hash,),
                        )
                        access_tok = _ACCESS_PREFIX + secrets.token_urlsafe(32)
                        refresh_tok = _REFRESH_PREFIX + secrets.token_urlsafe(32)
                        at_exp = datetime.now(timezone.utc) + timedelta(seconds=ACCESS_TOKEN_TTL_SECONDS)
                        cur.execute(
                            """
                            INSERT INTO agent_grants (
                                user_id, client_id, client_name, grant_type,
                                token_hash, refresh_token_hash, scopes, resource,
                                max_order_amount, expires_at
                            ) VALUES (%s, %s, %s, 'oauth', %s, %s, %s::text[], %s, %s, %s)
                            """,
                            (
                                uid, db_cid, db_cname,
                                hash_token(access_tok), hash_token(refresh_tok),
                                list(db_scopes or []), db_res, db_max_amt, at_exp,
                            ),
                        )
            return JSONResponse(
                {
                    "access_token": access_tok,
                    "token_type": "Bearer",
                    "expires_in": ACCESS_TOKEN_TTL_SECONDS,
                    "refresh_token": refresh_tok,
                    "scope": " ".join(db_scopes or []),
                    "resource": db_res,
                }
            )

        if grant_type == "refresh_token":
            raw_rt = str(data.get("refresh_token") or "")
            if not raw_rt:
                return JSONResponse(status_code=400, content={"error": "invalid_request"})
            rt_hash = hash_token(raw_rt)
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT id, scopes, resource
                            FROM agent_grants
                            WHERE refresh_token_hash = %s AND revoked_at IS NULL
                            FOR UPDATE
                            """,
                            (rt_hash,),
                        )
                        row = cur.fetchone()
                        if row is None:
                            return JSONResponse(status_code=400, content={"error": "invalid_grant"})
                        gid, scopes_list, db_res = row
                        if _normalize_resource_url(db_res) != canonical_res and data.get("resource"):
                            req_res = _normalize_resource_url(str(data.get("resource")))
                            if req_res != _normalize_resource_url(db_res):
                                return JSONResponse(status_code=400, content={"error": "invalid_target"})
                        new_at = _ACCESS_PREFIX + secrets.token_urlsafe(32)
                        new_rt = _REFRESH_PREFIX + secrets.token_urlsafe(32)
                        new_exp = datetime.now(timezone.utc) + timedelta(seconds=ACCESS_TOKEN_TTL_SECONDS)
                        cur.execute(
                            """
                            UPDATE agent_grants
                            SET token_hash = %s, refresh_token_hash = %s, expires_at = %s, last_used_at = now()
                            WHERE id = %s
                            """,
                            (hash_token(new_at), hash_token(new_rt), new_exp, gid),
                        )
            return JSONResponse(
                {
                    "access_token": new_at,
                    "token_type": "Bearer",
                    "expires_in": ACCESS_TOKEN_TTL_SECONDS,
                    "refresh_token": new_rt,
                    "scope": " ".join(scopes_list or []),
                    "resource": db_res,
                }
            )

        return JSONResponse(status_code=400, content={"error": "unsupported_grant_type"})

    @router.post("/oauth/revoke")
    async def oauth_revoke(request: Request) -> JSONResponse:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            data = await request.json()
        else:
            form = await request.form()
            data = dict(form)
        raw_tok = str(data.get("token") or "").strip()
        if raw_tok:
            digest = hash_token(raw_tok)
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            UPDATE agent_grants
                            SET revoked_at = now()
                            WHERE (token_hash = %s OR refresh_token_hash = %s) AND revoked_at IS NULL
                            """,
                            (digest, digest),
                        )
        return JSONResponse({"revoked": True})

    # --- Customer Connected Agents Management API ---
    @router.get("/api/agents/grants")
    def list_agent_grants(current_user: UserProfile = Depends(get_current_user_dep)) -> dict[str, Any]:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, client_id, client_name, grant_type, scopes, resource,
                           max_order_amount, expires_at, revoked_at, last_used_at, created_at
                    FROM agent_grants
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    LIMIT 50
                    """,
                    (current_user.id,),
                )
                grant_rows = cur.fetchall()
                cur.execute(
                    """
                    SELECT id, grant_id, client_id, tool_name, arguments_summary, status, order_id, created_at
                    FROM agent_audit_log
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    LIMIT 50
                    """,
                    (current_user.id,),
                )
                audit_rows = cur.fetchall()
        return {
            "grants": [
                {
                    "id": str(r[0]),
                    "client_id": r[1],
                    "client_name": r[2],
                    "grant_type": r[3],
                    "scopes": list(r[4] or []),
                    "resource": r[5],
                    "max_order_amount": str(r[6]) if r[6] is not None else None,
                    "expires_at": r[7].isoformat() if r[7] else None,
                    "revoked_at": r[8].isoformat() if r[8] else None,
                    "last_used_at": r[9].isoformat() if r[9] else None,
                    "created_at": r[10].isoformat() if r[10] else None,
                    "active": r[8] is None,
                }
                for r in grant_rows
            ],
            "audit_log": [
                {
                    "id": str(r[0]),
                    "grant_id": str(r[1]) if r[1] else None,
                    "client_id": r[2],
                    "tool_name": r[3],
                    "arguments_summary": r[4],
                    "status": r[5],
                    "order_id": str(r[6]) if r[6] else None,
                    "created_at": r[7].isoformat() if r[7] else None,
                }
                for r in audit_rows
            ],
            "scopes_supported": list(MCP_SCOPES_SUPPORTED),
        }

    @router.post("/api/agents/pat", status_code=201)
    def create_agent_pat(
        request: Request,
        payload: CreatePATRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        scopes = parse_scopes(payload.scopes)
        if not scopes:
            raise HTTPException(status_code=422, detail="Select at least one valid scope.")
        try:
            max_amt = _parse_optional_amount(payload.max_order_amount)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raw_pat = _PAT_PREFIX + secrets.token_urlsafe(32)
        expires_at = datetime.now(timezone.utc) + timedelta(days=payload.expires_in_days)
        res_url = get_canonical_mcp_resource(request)
        cid = "pat_" + secrets.token_hex(6)
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO agent_grants (
                            user_id, client_id, client_name, grant_type,
                            token_hash, scopes, resource, max_order_amount, expires_at
                        ) VALUES (%s, %s, %s, 'pat', %s, %s::text[], %s, %s, %s)
                        RETURNING id, created_at
                        """,
                        (
                            current_user.id, cid, payload.client_name.strip(),
                            hash_token(raw_pat), scopes, res_url, max_amt, expires_at,
                        ),
                    )
                    gid, created_at = cur.fetchone()
        return {
            "id": str(gid),
            "client_id": cid,
            "client_name": payload.client_name.strip(),
            "token": raw_pat,  # shown ONCE
            "scopes": scopes,
            "resource": res_url,
            "max_order_amount": str(max_amt) if max_amt is not None else None,
            "expires_at": expires_at.isoformat(),
            "created_at": created_at.isoformat() if created_at else None,
        }

    @router.patch("/api/agents/grants/{grant_id}")
    def update_agent_grant(
        grant_id: str,
        payload: UpdateGrantRequest,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        try:
            gid = UUID(grant_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="Grant not found.") from None
        updates: list[str] = []
        params: list[Any] = []
        if payload.scopes is not None:
            sc = parse_scopes(payload.scopes)
            if not sc:
                raise HTTPException(status_code=422, detail="At least one valid scope required.")
            updates.append("scopes = %s::text[]")
            params.append(sc)
        if "max_order_amount" in payload.model_fields_set:
            try:
                max_amt = _parse_optional_amount(payload.max_order_amount)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            updates.append("max_order_amount = %s")
            params.append(max_amt)
        if not updates:
            raise HTTPException(status_code=422, detail="No fields to update.")
        params.extend([gid, current_user.id])
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        UPDATE agent_grants
                        SET {', '.join(updates)}
                        WHERE id = %s AND user_id = %s AND revoked_at IS NULL
                        RETURNING id, scopes, max_order_amount
                        """,
                        tuple(params),
                    )
                    row = cur.fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Active grant not found.")
        return {
            "id": str(row[0]),
            "scopes": list(row[1] or []),
            "max_order_amount": str(row[2]) if row[2] is not None else None,
        }

    @router.delete("/api/agents/grants/{grant_id}")
    def revoke_agent_grant(
        grant_id: str,
        current_user: UserProfile = Depends(get_current_user_dep),
    ) -> dict[str, Any]:
        try:
            gid = UUID(grant_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="Grant not found.") from None
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE agent_grants
                        SET revoked_at = now()
                        WHERE id = %s AND user_id = %s AND revoked_at IS NULL
                        """,
                        (gid, current_user.id),
                    )
                    if cur.rowcount == 0:
                        raise HTTPException(status_code=404, detail="Active grant not found.")
        return {"revoked": True, "id": str(gid)}

    # --- Over-Cap Order Customer Approval Endpoint (Task 3) ---
    @router.get("/approve-agent-order/{approval_token}", response_class=HTMLResponse)
    def approve_agent_order_get(approval_token: str) -> HTMLResponse:
        digest = hash_token(approval_token.strip())
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.client_name, a.total_amount, a.max_order_amount, a.status,
                           a.expires_at, q.items_snapshot, q.delivery_address
                    FROM mcp_order_approvals a
                    JOIN mcp_order_quotes q ON q.token_hash = a.quote_token_hash
                    WHERE a.token_hash = %s
                    """,
                    (digest,),
                )
                row = cur.fetchone()
        if row is None:
            return HTMLResponse("<h1>Approval link not found</h1>", status_code=404)
        cname, total, cap, st, exp, items_snap, addr = row
        esc = html_lib.escape
        items_list = items_snap if isinstance(items_snap, list) else json.loads(items_snap or "[]")
        items_html = "".join(
            f"<li>{esc(str(it.get('quantity', 1)))}× {esc(str(it.get('dish_name', 'item')))} — Rs {esc(str(it.get('line_total', '')))}</li>"
            for it in items_list
        )
        action_html = (
            "<form method='post'>"
            "<button name='decision' value='reject' type='submit'>Reject</button> "
            "<button name='decision' value='approve' type='submit' style='background:#e85a19;color:#fff'>Approve &amp; Place Order</button>"
            "</form>"
            if st == "pending"
            else f"<p><strong>Status:</strong> {esc(st)}</p>"
        )
        return HTMLResponse(
            f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><title>Approve Order — Twiggy</title>"
            f"<style>body{{font-family:system-ui,sans-serif;background:#faf8f5;padding:24px}}.card{{max-width:460px;margin:auto;background:#fff;padding:24px;border-radius:14px;border:1px solid #e6ddd4}}button{{padding:10px 14px;border-radius:8px;border:1px solid #e6ddd4;font-weight:700;cursor:pointer}}</style></head>"
            f"<body><div class='card'><h1>Over-Cap Order Approval</h1>"
            f"<p><strong>{esc(cname)}</strong> requested an order of <strong>Rs {esc(str(total))}</strong> "
            f"(above your cap of Rs {esc(str(cap))}).</p>"
            f"<ul>{items_html}</ul><p>Deliver to: {esc(str(addr or 'Saved address'))}</p>"
            f"<p>Expires: {esc(exp.isoformat())}</p>{action_html}</div></body></html>"
        )

    @router.post("/approve-agent-order/{approval_token}")
    async def approve_agent_order_post(approval_token: str, request: Request):
        from guardrails import check_dish_safety

        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            body = await request.json()
            decision = str(body.get("decision") or "reject")
        else:
            form = await request.form()
            decision = str(form.get("decision") or "reject")

        digest = hash_token(approval_token.strip())
        now_utc = datetime.now(timezone.utc)
        with get_connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT a.user_id, a.grant_id, a.client_name, a.quote_token_hash, a.total_amount,
                               a.status, a.expires_at,
                               q.cart_id, q.cart_version, q.restaurant_id, q.items_snapshot,
                               q.subtotal, q.delivery_fee, q.delivery_address, q.eta_minutes, q.consumed_at,
                               u.diet, u.allergens
                        FROM mcp_order_approvals a
                        JOIN mcp_order_quotes q ON q.token_hash = a.quote_token_hash
                        JOIN users u ON u.id = a.user_id
                        WHERE a.token_hash = %s
                        FOR UPDATE OF a, q
                        """,
                        (digest,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        raise HTTPException(status_code=404, detail="Approval link not found.")
                    (
                        uid, gid, cname, qhash, total_amt, a_status, a_exp,
                        cart_id, cart_ver, rid, items_snap, subtotal, del_fee, addr, eta, q_consumed,
                        u_diet, u_allergens,
                    ) = row
                    if a_status != "pending":
                        raise HTTPException(status_code=409, detail=f"Approval already {a_status}.")
                    exp_utc = a_exp if a_exp.tzinfo else a_exp.replace(tzinfo=timezone.utc)
                    if exp_utc <= now_utc or q_consumed is not None:
                        cur.execute("UPDATE mcp_order_approvals SET status='expired', resolved_at=now() WHERE token_hash=%s", (digest,))
                        raise HTTPException(status_code=410, detail="Approval link expired or quote already used.")

                    if decision != "approve":
                        cur.execute("UPDATE mcp_order_approvals SET status='rejected', resolved_at=now() WHERE token_hash=%s", (digest,))
                        return JSONResponse({"status": "rejected"}) if "application/json" in ctype else HTMLResponse("<h1>Order rejected.</h1>")

                    items_list = items_snap if isinstance(items_snap, list) else json.loads(items_snap or "[]")
                    d_ids = [str(it["dish_id"]) for it in items_list if it.get("dish_id")]
                    cur.execute(
                        """
                        SELECT d.id, d.name, d.veg_type, d.jain_friendly, d.allergens, d.allergen_status, r.is_open
                        FROM dishes d JOIN restaurants r ON r.id = d.restaurant_id
                        WHERE d.id = ANY(%s::text[])
                        """,
                        (d_ids,),
                    )
                    dmap = {str(x[0]): x for x in cur.fetchall()}
                    for it in items_list:
                        dr = dmap.get(str(it["dish_id"]))
                        if dr is None or not dr[6]:
                            raise HTTPException(status_code=400, detail="Restaurant closed or dish unavailable.")
                        sres = check_dish_safety(u_diet, list(u_allergens or []), dr[2], dr[3], list(dr[4] or []), dr[5])
                        if not sres.allowed:
                            raise HTTPException(status_code=400, detail=f"Guardrail blocked {dr[1]}: {sres.message}")

                    hv_req = Decimal(str(total_amt)) > Decimal("2000.00")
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
                            uid, cart_id, max(1, int(cart_ver)), rid,
                            json.dumps(items_list), subtotal, del_fee, total_amt,
                            hv_req, hv_req, addr, eta, now_utc + timedelta(minutes=15), now_utc,
                        ),
                    )
                    conf_id = cur.fetchone()[0]
                    cur.execute(
                        """
                        INSERT INTO orders (
                            user_id, restaurant_id, confirmation_id, status,
                            subtotal, delivery_fee, total_amount, delivery_address, eta_minutes
                        ) VALUES (%s, %s, %s, 'PLACED', %s, %s, %s, %s, %s)
                        RETURNING id
                        """,
                        (uid, rid, conf_id, subtotal, del_fee, total_amt, addr, eta),
                    )
                    order_id = cur.fetchone()[0]
                    for it in items_list:
                        cur.execute(
                            """
                            INSERT INTO order_items (order_id, dish_id, dish_name, unit_price, quantity, line_total)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            """,
                            (order_id, it["dish_id"], it["dish_name"], it["unit_price"], it["quantity"], it["line_total"]),
                        )
                    cur.execute("UPDATE mcp_order_quotes SET consumed_at=now() WHERE token_hash=%s", (qhash,))
                    cur.execute("UPDATE mcp_order_approvals SET status='approved', order_id=%s, resolved_at=now() WHERE token_hash=%s", (order_id, digest))
        if "application/json" in ctype:
            return JSONResponse({"status": "approved", "order_id": str(order_id)})
        return HTMLResponse(f"<h1>Order approved!</h1><p>Order ID: {html_lib.escape(str(order_id))}</p>")

    return router
