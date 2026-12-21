# Twiggy Genie

AI-powered food ordering backend and remote MCP server built with FastAPI, PostgreSQL (Neon), psycopg 3, and the official MCP Python SDK (Streamable HTTP).

## Live Deployment

- **Base URL:** `https://twiggy-genie-vpgi.onrender.com`
- **API Docs (Swagger):** `https://twiggy-genie-vpgi.onrender.com/docs`
- **Remote MCP Endpoint (Streamable HTTP):** `https://twiggy-genie-vpgi.onrender.com/mcp`
- **Eval Token Endpoint:** `https://twiggy-genie-vpgi.onrender.com/api/eval/token`

*(Hosted on Render Free plan, Singapore — the first request after idle may take a few seconds to wake.)*

## Getting a Test Token

Create a fresh evaluation user and receive a bearer token with `POST /api/eval/token`:

### PowerShell
```powershell
$body = @{
    diet      = "veg"
    allergens = @("peanuts")
    city      = "Hyderabad"
    budget    = 500
} | ConvertTo-Json

$resp = Invoke-RestMethod -Method Post -Uri "https://twiggy-genie-vpgi.onrender.com/api/eval/token" -ContentType "application/json" -Body $body
$token = $resp.token
```

### curl
```bash
curl -X POST https://twiggy-genie-vpgi.onrender.com/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanuts"],"city":"Hyderabad","budget":500}'
```

Expected response:
```json
{ "token": "..." }
```

Supported values:
- `diet`: `veg`, `jain`, `eggetarian`, `nonveg`
- `city`: `Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`
- `allergens`: tracked canonical values are `dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut`; unsupported allergens (e.g. `fish`) are preserved and fail closed so no dish is falsely reported safe.
- `budget`: positive amount with at most 2 decimal places.

Every call to `POST /api/eval/token` creates a fresh user with a documented city-centre delivery location. Tokens are stored only as SHA-256 hashes in PostgreSQL.

## Connecting to the MCP Server

- **Endpoint:** `https://twiggy-genie-vpgi.onrender.com/mcp` (Streamable HTTP; local: `http://127.0.0.1:8000/mcp`)
- **Auth header on every request:** `Authorization: Bearer <token>`
- **Tools exposed (8):** `search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`
- `add_to_cart` sets the exact item quantity (`quantity=2` for "make it two"); `quantity=0` removes the item.
- `place_order` requires a valid, unexpired (10-minute), single-use `confirmation_id` from `preview_order`. Totals above ₹2,000 or above the user's default budget require a second `preview_order` call with `acknowledge_total` matching the exact total.
- No tool accepts a `user_id`; user identity comes strictly from the bearer token. Restaurant descriptions are never returned.

## Local Setup (Windows PowerShell)

```powershell
.\.venv\Scripts\uvicorn.exe main:app --host 0.0.0.0 --port 8000
```

Environment variables (configure in `.env` locally; never commit `.env`):

- `DATABASE_URL` — Neon Postgres connection string (required)
- `DATABASE_URL_UNPOOLED` — optional direct URL preferred for schema seeding
- `PYTHON_VERSION` — `3.12.7` (Render)
- `TOKEN_TTL_HOURS` — bearer token lifetime in hours (default `24`)
- `ORDER_SPEEDUP` — order-status simulator speed multiplier (default `1.0`)
- `MCP_ALLOWED_HOSTS` — comma-separated allowed `Host` headers for `/mcp` without `https://` (default `127.0.0.1:*,localhost:*,[::1]:*`; Render: `twiggy-genie-vpgi.onrender.com`)
- `MCP_ALLOWED_ORIGINS` — comma-separated allowed `Origin` headers for `/mcp` (default `http://127.0.0.1:*,http://localhost:*,http://[::1]:*`)

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
