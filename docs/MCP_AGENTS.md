# Connecting External AI Agents to Twiggy MCP

Twiggy exposes a universal **MCP Server** (`mcp==2.4.0`) supporting both:
- **Remote Streamable HTTP** at `https://<your-render-url>/mcp` with **OAuth 2.1 + PKCE (`S256`)** (RFC 9728 / RFC 8414 / RFC 9207 / DCR / CIMD).
- **Local `stdio`** transport via `python -m mcp_server --transport stdio` using a scoped **Personal Access Token (PAT)** minted in Twiggy → **Agents** (`#agents`).

All legacy Twiggy session tokens continue to work against the 8 internal Genie tools on `/mcp`. OAuth access tokens (`twg_at_*`) and PATs (`twg_pat_*`) automatically receive the full 21-tool scoped surface and 3 read-only resources (`twiggy://me/profile`, `twiggy://me/cart`, `twiggy://me/schedules`).

---

## Discovery Endpoints
- Protected Resource Metadata (RFC 9728): `GET https://<your-render-url>/.well-known/oauth-protected-resource/mcp`
- Authorization Server Metadata (RFC 8414): `GET https://<your-render-url>/.well-known/oauth-authorization-server`
- Dynamic Client Registration (DCR): `POST https://<your-render-url>/oauth/register`
- Token Exchange / Refresh: `POST https://<your-render-url>/oauth/token`
- Token Revocation: `POST https://<your-render-url>/oauth/revoke`

Supported scopes: `catalog:read`, `profile:read`, `cart:write`, `schedules:write`, `orders:write`.

---

## 1. Remote Streamable HTTP (OAuth 2.1)

### MCP Inspector
```bash
npx @modelcontextprotocol/inspector
```
- Transport: **Streamable HTTP**
- URL: `https://<your-render-url>/mcp`
- Auth: Click **Connect** → Inspector discovers `/.well-known/oauth-protected-resource/mcp`, runs DCR + PKCE `S256`, opens Twiggy's consent screen (set your per-order ₹ spend cap and approve scopes).

### Claude (Remote Connector / Custom MCP)
Add a custom remote MCP connector pointing to:
```
https://<your-render-url>/mcp
```
Claude automatically completes RFC 9728/8414 discovery, PKCE `S256`, and consent.

### ChatGPT / OpenAI Agents SDK
```python
from agents import Agent
from agents.mcp import MCPServerStreamableHttp

twiggy = MCPServerStreamableHttp(
    params={
        "url": "https://<your-render-url>/mcp",
        "headers": {"Authorization": "Bearer <OAUTH_OR_PAT_TOKEN>"},
    },
    name="Twiggy",
)
agent = Agent(name="Food Assistant", mcp_servers=[twiggy])
```

### Gemini / Google ADK
```python
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

tools = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://<your-render-url>/mcp",
        headers={"Authorization": "Bearer <OAUTH_OR_PAT_TOKEN>"},
    )
)
```

### Cursor (`.cursor/mcp.json`)
```json
{
  "mcpServers": {
    "twiggy": {
      "url": "https://<your-render-url>/mcp",
      "headers": {
        "Authorization": "Bearer ${TWIGGY_AGENT_TOKEN}"
      }
    }
  }
}
```

### VS Code Copilot (`.vscode/mcp.json`)
```json
{
  "servers": {
    "twiggy": {
      "type": "http",
      "url": "https://<your-render-url>/mcp",
      "headers": {
        "Authorization": "Bearer ${input:twiggy_token}"
      }
    }
  },
  "inputs": [
    {
      "id": "twiggy_token",
      "type": "promptString",
      "description": "Twiggy scoped PAT or OAuth access token",
      "password": true
    }
  ]
}
```

---

## 2. Local `stdio` Transport (Scoped PAT)

Mint a scoped PAT in Twiggy → **Agents** tab (`#agents`), copy the one-time `twg_pat_...` value, and configure your desktop client:

```json
{
  "mcpServers": {
    "twiggy-local": {
      "command": "python",
      "args": ["-m", "mcp_server", "--transport", "stdio"],
      "cwd": "/path/to/twiggy_genie",
      "env": {
        "DATABASE_URL": "postgresql://...",
        "TWIGGY_AGENT_TOKEN": "twg_pat_REPLACE_WITH_YOUR_TOKEN"
      }
    }
  }
}
```

---

## 3. Render Deployment Checklist

Set these environment variables on your Render web service:
- `DATABASE_URL` — Neon Postgres pooled connection string.
- `TWIGGY_PUBLIC_BASE_URL` — Canonical HTTPS URL (e.g. `https://twiggy-genie.onrender.com`, no trailing slash).
- `TWIGGY_JWT_SECRET` — Strong random secret (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) for signing single-use checkout `quote_token`s.
- `MCP_ALLOWED_HOSTS` — Comma-separated hosts (e.g. `twiggy-genie.onrender.com,127.0.0.1:*,localhost:*`).
- `MCP_ALLOWED_ORIGINS` — Allowed browser origins for CORS (e.g. `https://twiggy-genie.onrender.com,http://localhost:*`).
- `CORS_ALLOWED_ORIGINS` — Exposed origins for MCP Inspector / browser clients (exposes `Mcp-Session-Id`, `MCP-Protocol-Version`, `WWW-Authenticate`).
- `ENABLE_SCHEDULE_RUNNER` — `true` (default; polls every `SCHEDULE_RUNNER_INTERVAL_SECONDS`, default `60`).

### Post-Deploy Smoke Checks
```bash
BASE="https://<your-render-url>"

# 1. Protected resource metadata (expect 200 JSON)
curl -fsS "$BASE/.well-known/oauth-protected-resource/mcp" | jq .

# 2. Authorization server metadata (expect 200 JSON with S256 & CIMD true)
curl -fsS "$BASE/.well-known/oauth-authorization-server" | jq .

# 3. Unauthenticated /mcp challenge (expect 401 + WWW-Authenticate header)
curl -i -s -X POST "$BASE/mcp" -H "Content-Type: application/json" -d '{}' | head -n 15
```
