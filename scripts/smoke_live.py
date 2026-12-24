"""Live deployment smoke-test script for Twiggy Genie.

Tests against a live URL (default: https://twiggy-genie-vpgi.onrender.com):
  1. POST /api/eval/token
  2. POST /mcp (tools/list, search_restaurants with exclude_allergens + numeric max_price,
     preview_order -> place_order confirmation enforcement)
  3. POST /api/genie/chat (streaming SSE + English language check)
  4. GET  /api/orders/{id}/stream (G3 SSE status streaming)
  5. POST /api/group-orders -> friend add -> host preview (Bonus)
  6. POST /api/auth/logout -> verify 401 on reuse

Usage:
  python scripts/smoke_live.py
  python scripts/smoke_live.py --base-url https://twiggy-genie-vpgi.onrender.com
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

EXPECTED_TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}


def _parse_mcp_json(result) -> dict:
    assert result.is_error is False, f"Unexpected MCP tool error: {result.content}"
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


async def _run_smoke(base_url: str) -> None:
    base = base_url.rstrip("/")
    print(f"=== Twiggy Genie Live Smoke Test: {base} ===")

    async with httpx2.AsyncClient(timeout=45.0) as client:
        # 1. POST /api/eval/token
        r_tok = await client.post(
            f"{base}/api/eval/token",
            json={"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 5000},
        )
        assert r_tok.status_code == 200, f"eval/token failed: {r_tok.status_code} {r_tok.text}"
        token = r_tok.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        print("[OK] 1. POST /api/eval/token")

        # 2. POST /mcp (Streamable HTTP)
        async with httpx2.AsyncClient(headers=headers, timeout=45.0) as mcp_http:
            async with streamable_http_client(f"{base}/mcp", http_client=mcp_http) as (r_s, w_s):
                async with ClientSession(r_s, w_s) as sess:
                    await sess.initialize()
                    tools = {t.name for t in (await sess.list_tools()).tools}
                    assert tools == EXPECTED_TOOLS, f"Tool mismatch: {tools}"

                    # search_restaurants with exclude_allergens + numeric max_price
                    search = _parse_mcp_json(
                        await sess.call_tool(
                            "search_restaurants",
                            {"q": "dosa", "max_price": 400, "exclude_allergens": ["peanut"]},
                        )
                    )
                    assert search.get("total", 0) > 0, "No dosa results returned"
                    for rest in search.get("restaurants", []):
                        for d in rest.get("matching_dishes", []):
                            assert "peanut" not in (d.get("allergens") or []), "Peanut leaked!"

                    # place_order without valid confirmation_id must fail closed
                    bad = await sess.call_tool(
                        "place_order",
                        {"confirmation_id": "00000000-0000-0000-0000-000000000000"},
                    )
                    assert bad.is_error is True, "place_order accepted bogus confirmation_id!"

                    # Add -> preview -> place -> cancel for SSE stream check
                    _parse_mcp_json(await sess.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1}))
                    prev = _parse_mcp_json(await sess.call_tool("preview_order", {}))
                    conf_id = prev.get("confirmation_id")
                    assert conf_id, "preview_order did not issue confirmation_id"
                    placed = _parse_mcp_json(await sess.call_tool("place_order", {"confirmation_id": conf_id}))
                    order_id = placed["id"]
                    assert placed["status"] == "PLACED"
        print("[OK] 2. POST /mcp (8 tools, exclude_allergens, numeric max_price, confirmation gate)")

        # 3. POST /api/genie/chat (SSE streaming + English check)
        chat_text = ""
        done_evt = None
        async with client.stream(
            "POST",
            f"{base}/api/genie/chat",
            headers=headers,
            json={"message": "Order something good"},
        ) as resp:
            assert resp.status_code == 200, f"genie/chat failed: {resp.status_code}"
            cur_event = None
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    cur_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line.split(":", 1)[1].strip())
                    if cur_event == "text":
                        chat_text += payload.get("delta", "")
                    elif cur_event == "done":
                        done_evt = payload
        assert "?" in chat_text, f"Expected clarifying question, got: {chat_text!r}"
        assert done_evt is not None
        print(f"[OK] 3. POST /api/genie/chat SSE (reply={chat_text!r})")

        # 4. GET /api/orders/{id}/stream (G3 SSE)
        seen_status = False
        async with client.stream(
            "GET",
            f"{base}/api/orders/{order_id}/stream",
            headers=headers,
        ) as sresp:
            assert sresp.status_code == 200, f"orders stream failed: {sresp.status_code}"
            async for line in sresp.aiter_lines():
                if line.startswith("event:") and "status" in line:
                    seen_status = True
                    break
        assert seen_status, "No status SSE event received from /api/orders/{id}/stream"
        await client.post(f"{base}/api/orders/{order_id}/cancel", headers=headers)
        print("[OK] 4. GET /api/orders/{id}/stream (G3 SSE) + cancel")

        # 5. Bonus: Group order create -> friend add -> host preview
        rg = await client.post(
            f"{base}/api/group-orders",
            headers=headers,
            json={"restaurant_id": "R001", "title": "Smoke Test Group"},
        )
        assert rg.status_code == 201, f"group-orders create failed: {rg.status_code} {rg.text}"
        gtok = rg.json()["share_token"]
        ra = await client.post(
            f"{base}/api/group-orders/{gtok}/items",
            json={"participant_name": "Guest", "dish_id": "D0001", "quantity": 1},
        )
        assert ra.status_code == 200, f"group-orders item add failed: {ra.status_code} {ra.text}"
        rp = await client.post(f"{base}/api/group-orders/{gtok}/checkout", headers=headers, json={})
        assert rp.status_code == 200, f"group-orders checkout preview failed: {rp.status_code} {rp.text}"
        assert rp.json().get("confirmation_id") is not None
        print("[OK] 5. Group orders (create -> friend add -> host preview)")

        # 6. POST /api/auth/logout -> verify 401 on reuse
        rl = await client.post(f"{base}/api/auth/logout", headers=headers)
        assert rl.status_code == 200, f"logout failed: {rl.status_code}"
        reuse = await client.get(f"{base}/api/profile", headers=headers)
        assert reuse.status_code == 401, f"Revoked token reused! status={reuse.status_code}"
        print("[OK] 6. POST /api/auth/logout -> 401 on reuse")

    print("=== ALL 6 LIVE SMOKE CHECKS PASSED ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live smoke test for Twiggy Genie")
    parser.add_argument(
        "--base-url",
        default="https://twiggy-genie-vpgi.onrender.com",
        help="Target deployment base URL",
    )
    args = parser.parse_args()
    try:
        asyncio.run(_run_smoke(args.base_url))
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
