# Twiggy Genie

AI-powered food ordering backend and remote MCP server built with FastAPI, PostgreSQL (Neon), psycopg 3, and the official MCP Python SDK (Streamable HTTP).

## Setup (Windows PowerShell)

```powershell
.\.venv\Scripts\uvicorn.exe main:app --reload
```

Configure `.env` (never commit it):

- `DATABASE_URL` — Neon Postgres connection string (required)
- `DATABASE_URL_UNPOOLED` — optional direct URL preferred for schema seeding
- `TOKEN_TTL_HOURS` — bearer token lifetime in hours (default `24`)
- `ORDER_SPEEDUP` — order-status simulator speed multiplier (default `1.0`)
- `MCP_ALLOWED_HOSTS` — comma-separated allowed Host headers for `/mcp` (default `127.0.0.1:*,localhost:*,[::1]:*`)
- `MCP_ALLOWED_ORIGINS` — comma-separated allowed Origin headers for `/mcp` (default `http://127.0.0.1:*,http://localhost:*,http://[::1]:*`)

## Getting a Test Token

Create a fresh evaluation user and receive a bearer token with `POST /api/eval/token`:

```powershell
$body = @{
    diet      = "veg"
    allergens = @("peanuts")
    city      = "Hyderabad"
    budget    = 500
} | ConvertTo-Json

$resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/eval/token" -ContentType "application/json" -Body $body
$token = $resp.token
```

Supported values:
- `diet`: `veg`, `jain`, `eggetarian`, `nonveg`
- `city`: `Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`
- `allergens`: tracked canonical values are `dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut`; unsupported allergens (e.g. `fish`) are preserved and fail closed so no dish is falsely reported safe.
- `budget`: positive amount with at most 2 decimal places.

Tokens are stored only as SHA-256 hashes in PostgreSQL.

## Connecting to the MCP Server

- Endpoint: `http://127.0.0.1:8000/mcp` (Streamable HTTP)
- Auth header on every request: `Authorization: Bearer <token>`
- Tools exposed: `search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`.
- `add_to_cart` sets the exact item quantity (`quantity=2` for "make it two"); `quantity=0` removes the item.
- `place_order` requires a valid, unexpired, single-use `confirmation_id` from `preview_order`. Totals above ₹2,000 or above the user's default budget require a second `preview_order` call with `acknowledge_total` matching the exact total.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
