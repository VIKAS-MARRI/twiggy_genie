"""Unit tests for Task 1/4: Delegated OAuth 2.1 + PKCE + PAT auth layer (mcp_auth.py)."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import mcp_auth
from auth import UserProfile, hash_password, hash_token


def _user(uid=None) -> UserProfile:
    return UserProfile(
        id=uid or uuid4(),
        email="alice@example.com",
        is_eval=False,
        diet="veg",
        allergens=["peanut"],
        city="Bengaluru",
        default_budget=Decimal("500.00"),
        delivery_address="1 MG Rd",
        delivery_lat=Decimal("12.96801"),
        delivery_lng=Decimal("77.58710"),
        created_at=datetime.now(timezone.utc),
    )


def _make_fake_auth_db():
    state = {
        "clients": {},
        "codes": {},
        "grants": {},
        "users": {},
        "audit": [],
    }

    class _Cur:
        def __init__(self):
            self._one = None
            self._all = []
            self.rowcount = 0

        def __enter__(self): return self
        def __exit__(self, *_a): return False

        def execute(self, sql, params=None):
            s = " ".join(sql.split())
            self._one = None
            self._all = []
            self.rowcount = 0
            if "INSERT INTO oauth_clients" in s:
                cid, cname, uris_json = params
                import json
                state["clients"][cid] = (cid, cname, json.loads(uris_json), "dcr")
                self.rowcount = 1
            elif "FROM oauth_clients WHERE client_id" in s:
                self._one = state["clients"].get(params[0])
            elif "SELECT id, password_hash FROM users WHERE email" in s:
                u = state["users"].get(params[0])
                self._one = (u["id"], u["pw_hash"]) if u else None
            elif "INSERT INTO oauth_auth_codes" in s:
                ch, cid, uid, ruri, scopes, chal, res, max_amt, exp = params
                state["codes"][ch] = {
                    "code_hash": ch, "client_id": cid, "user_id": uid, "redirect_uri": ruri,
                    "scopes": list(scopes), "code_challenge": chal, "resource": res,
                    "max_order_amount": max_amt, "expires_at": exp, "used_at": None,
                }
                self.rowcount = 1
            elif "FROM oauth_auth_codes c" in s:
                c = state["codes"].get(params[0])
                if c:
                    cl = state["clients"].get(c["client_id"])
                    self._one = (
                        c["client_id"], cl[1] if cl else c["client_id"], c["user_id"],
                        c["redirect_uri"], c["scopes"], c["code_challenge"],
                        c["resource"], c["max_order_amount"], c["expires_at"], c["used_at"],
                    )
            elif "UPDATE oauth_auth_codes SET used_at" in s:
                c = state["codes"].get(params[0])
                if c:
                    c["used_at"] = datetime.now(timezone.utc)
                    self.rowcount = 1
            elif "INSERT INTO agent_grants" in s:
                gid = uuid4()
                now = datetime.now(timezone.utc)
                if "'oauth'" in s:
                    uid, cid, cname, th, rth, scopes, res, max_amt, exp = params
                    gtype = "oauth"
                else:
                    uid, cid, cname, th, scopes, res, max_amt, exp = params
                    rth = None
                    gtype = "pat"
                state["grants"][gid] = {
                    "id": gid, "user_id": uid, "client_id": cid, "client_name": cname,
                    "grant_type": gtype, "token_hash": th, "refresh_token_hash": rth,
                    "scopes": list(scopes), "resource": res, "max_order_amount": max_amt,
                    "expires_at": exp, "revoked_at": None, "last_used_at": None, "created_at": now,
                }
                self._one = (gid, now)
                self.rowcount = 1
            elif "FROM agent_grants WHERE token_hash" in s:
                for g in state["grants"].values():
                    if g["token_hash"] == params[0]:
                        self._one = (
                            g["id"], g["user_id"], g["client_id"], g["client_name"], g["grant_type"],
                            g["scopes"], g["resource"], g["max_order_amount"], g["expires_at"], g["revoked_at"],
                        )
                        break
            elif "UPDATE agent_grants SET revoked_at = now() WHERE (token_hash" in s:
                for g in state["grants"].values():
                    if (g["token_hash"] == params[0] or g["refresh_token_hash"] == params[1]) and g["revoked_at"] is None:
                        g["revoked_at"] = datetime.now(timezone.utc)
                        self.rowcount += 1
            elif "UPDATE agent_grants SET revoked_at = now() WHERE id" in s:
                g = state["grants"].get(params[0])
                if g and g["user_id"] == params[1] and g["revoked_at"] is None:
                    g["revoked_at"] = datetime.now(timezone.utc)
                    self.rowcount = 1
            elif "FROM agent_grants WHERE refresh_token_hash" in s:
                for g in state["grants"].values():
                    if g["refresh_token_hash"] == params[0] and g["revoked_at"] is None:
                        self._one = (g["id"], g["scopes"], g["resource"])
                        break
            elif "UPDATE agent_grants SET token_hash" in s:
                new_th, new_rth, new_exp, gid = params
                g = state["grants"].get(gid)
                if g:
                    g["token_hash"] = new_th
                    g["refresh_token_hash"] = new_rth
                    g["expires_at"] = new_exp
                    self.rowcount = 1
            elif "FROM agent_grants WHERE user_id" in s:
                self._all = [
                    (
                        g["id"], g["client_id"], g["client_name"], g["grant_type"],
                        g["scopes"], g["resource"], g["max_order_amount"],
                        g["expires_at"], g["revoked_at"], g["last_used_at"], g["created_at"],
                    )
                    for g in state["grants"].values() if g["user_id"] == params[0]
                ]
            elif "FROM agent_audit_log WHERE user_id" in s:
                self._all = []

        def fetchone(self): return self._one
        def fetchall(self): return self._all

    class _Conn:
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def cursor(self): return _Cur()
        def transaction(self): return self

    return (lambda: _Conn()), state


def test_rfc9728_and_rfc8414_discovery_metadata(monkeypatch) -> None:
    monkeypatch.setenv("TWIGGY_PUBLIC_BASE_URL", "https://twiggy.example")
    app = FastAPI()
    app.include_router(mcp_auth.register_mcp_auth_routes(lambda: _user()))
    with TestClient(app) as c:
        r1 = c.get("/.well-known/oauth-protected-resource/mcp")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["resource"] == "https://twiggy.example/mcp"
        assert d1["authorization_servers"] == ["https://twiggy.example"]
        assert set(d1["scopes_supported"]) == set(mcp_auth.MCP_SCOPES_SUPPORTED)
        assert d1["bearer_methods_supported"] == ["header"]

        r2 = c.get("/.well-known/oauth-authorization-server")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["code_challenge_methods_supported"] == ["S256"]
        assert d2["client_id_metadata_document_supported"] is True
        assert d2["authorization_response_iss_parameter_supported"] is True


def test_pkce_s256_oauth_flow_iss_and_audience_mismatch(monkeypatch) -> None:
    monkeypatch.setenv("TWIGGY_PUBLIC_BASE_URL", "http://testserver")
    fake_conn, state = _make_fake_auth_db()
    user = _user()
    state["users"]["alice@example.com"] = {"id": user.id, "pw_hash": hash_password("SecretPass123!")}
    monkeypatch.setattr(mcp_auth, "get_connection", fake_conn)
    monkeypatch.setattr(mcp_auth, "fetch_user_profile", lambda _c, _uid: user)

    app = FastAPI()
    app.include_router(mcp_auth.register_mcp_auth_routes(lambda: user))
    with TestClient(app) as c:
        # 1. Dynamic Client Registration
        reg = c.post(
            "/oauth/register",
            json={"client_name": "Claude Test", "redirect_uris": ["http://127.0.0.1:9999/cb"]},
        )
        assert reg.status_code == 201
        client_id = reg.json()["client_id"]

        # 2. Authorize with PKCE S256
        verifier = secrets.token_urlsafe(48)
        challenge = mcp_auth.compute_s256_challenge(verifier)
        auth_get = c.get(
            "/oauth/authorize",
            params={
                "client_id": client_id,
                "redirect_uri": "http://127.0.0.1:9999/cb",
                "response_type": "code",
                "scope": "catalog:read cart:write",
                "state": "st123",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "resource": "http://testserver/mcp",
            },
        )
        assert auth_get.status_code == 200
        assert "Claude Test" in auth_get.text

        # 3. Approve consent -> redirect with code, state, and RFC 9207 iss
        auth_post = c.post(
            "/oauth/authorize",
            data={
                "client_id": client_id,
                "redirect_uri": "http://127.0.0.1:9999/cb",
                "state": "st123",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "resource": "http://testserver/mcp",
                "scopes": ["catalog:read", "cart:write"],
                "max_order_amount": "750",
                "email": "alice@example.com",
                "password": "SecretPass123!",
                "decision": "approve",
            },
            follow_redirects=False,
        )
        assert auth_post.status_code == 302
        loc = auth_post.headers["location"]
        assert "iss=http%3A%2F%2Ftestserver" in loc
        assert "state=st123" in loc
        from urllib.parse import parse_qs, urlparse
        code = parse_qs(urlparse(loc).query)["code"][0]

        # 4. Wrong PKCE verifier rejected
        bad_tok = c.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": "x" * 60,
                "redirect_uri": "http://127.0.0.1:9999/cb",
                "client_id": client_id,
            },
        )
        assert bad_tok.status_code == 400

        # 5. Valid PKCE exchange succeeds
        tok_r = c.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": "http://127.0.0.1:9999/cb",
                "client_id": client_id,
                "resource": "http://testserver/mcp",
            },
        )
        assert tok_r.status_code == 200
        tok_data = tok_r.json()
        access_tok = tok_data["access_token"]
        assert tok_data["expires_in"] == 3600

        # 6. Verify bearer token, audience mismatch rejection, and scope enforcement
        p = mcp_auth.verify_mcp_bearer_token(
            access_tok, expected_resource="http://testserver/mcp", required_scope="cart:write"
        )
        assert p.user_id == user.id
        assert p.max_order_amount == Decimal("750.00")

        with pytest.raises(mcp_auth.MCPAuthError) as aud_exc:
            mcp_auth.verify_mcp_bearer_token(access_tok, expected_resource="https://other.example/mcp")
        assert aud_exc.value.status_code == 401

        with pytest.raises(mcp_auth.MCPAuthError) as sc_exc:
            mcp_auth.verify_mcp_bearer_token(
                access_tok, expected_resource="http://testserver/mcp", required_scope="orders:write"
            )
        assert sc_exc.value.status_code == 403
        assert "orders:write" in sc_exc.value.www_authenticate_header("http://testserver/.well-known/oauth-protected-resource/mcp")


def test_pat_create_list_revoke_and_ssrf_block(monkeypatch) -> None:
    monkeypatch.setenv("TWIGGY_PUBLIC_BASE_URL", "http://testserver")
    fake_conn, state = _make_fake_auth_db()
    user = _user()
    monkeypatch.setattr(mcp_auth, "get_connection", fake_conn)
    monkeypatch.setattr(mcp_auth, "fetch_user_profile", lambda _c, _uid: user)

    app = FastAPI()
    app.include_router(mcp_auth.register_mcp_auth_routes(lambda: user))
    with TestClient(app) as c:
        pat_r = c.post(
            "/api/agents/pat",
            json={"client_name": "Cursor CLI", "scopes": ["catalog:read"], "max_order_amount": 500},
        )
        assert pat_r.status_code == 201
        raw_pat = pat_r.json()["token"]
        gid = pat_r.json()["id"]
        assert raw_pat.startswith("twg_pat_")
        # Raw token is NOT stored anywhere in grants
        stored_hashes = [g["token_hash"] for g in state["grants"].values()]
        assert raw_pat not in stored_hashes
        assert hash_token(raw_pat) in stored_hashes

        # Revoke immediately invalidates verify_mcp_bearer_token
        rev_r = c.delete(f"/api/agents/grants/{gid}")
        assert rev_r.status_code == 200
        with pytest.raises(mcp_auth.MCPAuthError) as exc_info:
            mcp_auth.verify_mcp_bearer_token(raw_pat)
        assert exc_info.value.status_code == 401

    # SSRF checks block loopback/private/http URLs
    assert mcp_auth.is_safe_public_https_url("http://example.com/client.json") is False
    assert mcp_auth.is_safe_public_https_url("https://127.0.0.1/client.json") is False
    assert mcp_auth.is_safe_public_https_url("https://localhost/client.json") is False
