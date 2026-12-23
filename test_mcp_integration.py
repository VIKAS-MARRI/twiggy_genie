"""Task 4/4: End-to-end delegated MCP integration tests against live Neon Postgres."""

from __future__ import annotations

import asyncio
import json
import secrets
from urllib.parse import parse_qs, urlparse

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import mcp_auth
from db import get_connection

pytestmark = pytest.mark.integration


def _parse_mcp_json(result) -> dict:
    assert result.is_error is False, f"Unexpected tool error: {result.content}"
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


def _cleanup_user(user_id: str) -> None:
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("DELETE FROM agent_audit_log WHERE user_id = %s::uuid", (user_id,))
                cur.execute(
                    "DELETE FROM mcp_order_approvals WHERE user_id = %s::uuid", (user_id,)
                )
                cur.execute(
                    "DELETE FROM mcp_order_quotes WHERE user_id = %s::uuid", (user_id,)
                )
                cur.execute("DELETE FROM oauth_auth_codes WHERE user_id = %s::uuid", (user_id,))
                cur.execute("DELETE FROM agent_grants WHERE user_id = %s::uuid", (user_id,))
                cur.execute(
                    "DELETE FROM scheduled_order_dispatches WHERE schedule_id IN (SELECT id FROM scheduled_orders WHERE user_id = %s::uuid)",
                    (user_id,),
                )
                cur.execute("DELETE FROM scheduled_orders WHERE user_id = %s::uuid", (user_id,))
                cur.execute("DELETE FROM diet_profiles WHERE user_id = %s::uuid", (user_id,))
                cur.execute(
                    "DELETE FROM order_items WHERE order_id IN (SELECT id FROM orders WHERE user_id = %s::uuid)",
                    (user_id,),
                )
                cur.execute("DELETE FROM orders WHERE user_id = %s::uuid", (user_id,))
                cur.execute("DELETE FROM confirmations WHERE user_id = %s::uuid", (user_id,))
                cur.execute(
                    "DELETE FROM cart_items WHERE cart_id IN (SELECT id FROM carts WHERE user_id = %s::uuid)",
                    (user_id,),
                )
                cur.execute("DELETE FROM carts WHERE user_id = %s::uuid", (user_id,))
                cur.execute("DELETE FROM tokens WHERE user_id = %s::uuid", (user_id,))
                cur.execute("DELETE FROM users WHERE id = %s::uuid", (user_id,))


def test_full_delegated_oauth_mcp_lifecycle_on_neon(shared_live_server_url: str, monkeypatch) -> None:
    import smart_features as sf

    mcp_auth.ensure_mcp_auth_tables()
    sf.ensure_smart_tables()

    base = shared_live_server_url.rstrip("/")
    monkeypatch.setenv("TWIGGY_PUBLIC_BASE_URL", base)
    email = f"mcp_e2e_{secrets.token_hex(6)}@example.com"
    password = "StrongPassword123!"
    user_id = None
    dcr_client_id = None

    try:
        with httpx2.Client(timeout=30.0) as c:
            # 1. Unauthenticated /mcp -> 401 + RFC 9728 metadata
            r_unauth = c.post(f"{base}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert r_unauth.status_code == 401
            assert "/.well-known/oauth-protected-resource/mcp" in r_unauth.headers.get("www-authenticate", "")

            # Signup real user (with password for OAuth consent form)
            sr = c.post(
                f"{base}/api/auth/signup",
                json={
                    "email": email,
                    "password": password,
                    "city": "Bengaluru",
                    "diet": "veg",
                    "allergens": [],
                    "default_budget": "2000",
                },
            )
            assert sr.status_code == 201, sr.text
            cust_token = sr.json()["token"]
            user_id = sr.json()["user"]["id"]
            cust_headers = {"Authorization": f"Bearer {cust_token}"}

            # 2. DCR + PKCE S256 OAuth flow
            reg = c.post(
                f"{base}/oauth/register",
                json={"client_name": "E2E Inspector", "redirect_uris": ["http://127.0.0.1:9999/cb"]},
            )
            assert reg.status_code == 201, reg.text
            dcr_client_id = reg.json()["client_id"]

            verifier = secrets.token_urlsafe(48)
            challenge = mcp_auth.compute_s256_challenge(verifier)
            auth_post = c.post(
                f"{base}/oauth/authorize",
                data={
                    "client_id": dcr_client_id,
                    "redirect_uri": "http://127.0.0.1:9999/cb",
                    "state": "xyz",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "resource": f"{base}/mcp",
                    "scopes": list(mcp_auth.MCP_SCOPES_SUPPORTED),
                    "max_order_amount": "1500",
                    "email": email,
                    "password": password,
                    "decision": "approve",
                },
                follow_redirects=False,
            )
            assert auth_post.status_code == 302, auth_post.text
            code = parse_qs(urlparse(auth_post.headers["location"]).query)["code"][0]

            tok_r = c.post(
                f"{base}/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "code_verifier": verifier,
                    "redirect_uri": "http://127.0.0.1:9999/cb",
                    "client_id": dcr_client_id,
                    "resource": f"{base}/mcp",
                },
            )
            assert tok_r.status_code == 200, tok_r.text
            access_token = tok_r.json()["access_token"]

            # 3. Authenticated MCP lifecycle: history-first -> add_to_cart -> preview -> place -> status
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT d.id
                        FROM dishes d JOIN restaurants r ON r.id = d.restaurant_id
                        WHERE r.city = 'Bengaluru' AND r.is_open IS TRUE
                          AND d.is_available IS TRUE AND d.veg_type = 'veg'
                          AND d.allergen_status = 'known' AND d.price <= 400
                        LIMIT 1
                        """
                    )
                    dish_id = cur.fetchone()[0]

            async def _run_mcp_flow():
                async with httpx2.AsyncClient(
                    headers={"Authorization": f"Bearer {access_token}"},
                    timeout=30.0,
                ) as hc:
                    async with streamable_http_client(f"{base}/mcp", http_client=hc) as (r_s, w_s):
                        async with ClientSession(r_s, w_s) as sess:
                            await sess.initialize()
                            tools = {t.name for t in (await sess.list_tools()).tools}
                            assert "preview_checkout" in tools and "place_order" in tools

                            hist = _parse_mcp_json(await sess.call_tool("get_history_first_recommendations", {"meal_slot": "lunch"}))
                            assert "recommendations" in hist

                            _parse_mcp_json(await sess.call_tool("add_to_cart", {"dish_id": dish_id, "quantity": 1}))
                            prev = _parse_mcp_json(await sess.call_tool("preview_checkout", {}))
                            assert prev["guardrails_passed"] is True
                            placed = _parse_mcp_json(
                                await sess.call_tool(
                                    "place_order",
                                    {
                                        "quote_token": prev["quote_token"],
                                        "acknowledge_total": prev["total_amount"],
                                        "confirm_order": True,
                                    },
                                )
                            )
                            assert placed["status"] == "PLACED"
                            st = _parse_mcp_json(await sess.call_tool("get_order_status", {"order_id": placed["order_id"]}))
                            assert st["id"] == placed["order_id"]

                            # 4. Diet plan -> schedule create -> list -> cancel
                            plan_res = _parse_mcp_json(await sess.call_tool("plan_diet_meals", {"target_protein_g": 80, "target_carbs_g": 120, "plan_type": "single_meal"}))
                            assert "plan" in plan_res
                            sched = _parse_mcp_json(
                                await sess.call_tool(
                                    "create_scheduled_order",
                                    {
                                        "cadence": "daily",
                                        "scheduled_time": "13:00",
                                        "items": [{"dish_id": dish_id, "quantity": 1}],
                                    },
                                )
                            )
                            lst = _parse_mcp_json(await sess.call_tool("list_scheduled_orders", {}))
                            assert any(s["id"] == sched["id"] for s in lst["schedules"])
                            canc = _parse_mcp_json(await sess.call_tool("cancel_scheduled_order", {"schedule_id": sched["id"]}))
                            assert canc["status"] == "cancelled"

            asyncio.run(_run_mcp_flow())

            # 5. Insufficient scope PAT -> HTTP 403 + WWW-Authenticate scope challenge
            pat_r = c.post(
                f"{base}/api/agents/pat",
                headers=cust_headers,
                json={"client_name": "ReadOnly PAT", "scopes": ["catalog:read"], "max_order_amount": 500},
            )
            assert pat_r.status_code == 201
            ro_pat = pat_r.json()["token"]
            ro_id = pat_r.json()["id"]

            r_403 = c.post(
                f"{base}/mcp",
                headers={"Authorization": f"Bearer {ro_pat}"},
                json={
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {"name": "place_order", "arguments": {}},
                },
            )
            assert r_403.status_code == 403
            assert 'scope="orders:write"' in r_403.headers.get("www-authenticate", "")

            # 6. Immediate revocation -> 401
            rev_r = c.delete(f"{base}/api/agents/grants/{ro_id}", headers=cust_headers)
            assert rev_r.status_code == 200
            r_401 = c.post(
                f"{base}/mcp",
                headers={"Authorization": f"Bearer {ro_pat}"},
                json={"jsonrpc": "2.0", "id": 100, "method": "tools/list"},
            )
            assert r_401.status_code == 401

            # Audit log recorded tool calls
            grants_r = c.get(f"{base}/api/agents/grants", headers=cust_headers)
            assert grants_r.status_code == 200
            assert len(grants_r.json()["audit_log"]) >= 5
    finally:
        if user_id:
            _cleanup_user(user_id)
        if dcr_client_id:
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM oauth_clients WHERE client_id = %s", (dcr_client_id,))
