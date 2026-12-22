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

Unit tests only (without live database/server integration tests):

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not integration" -v
```

## Evaluation Results

Executed all 40 supplied intents end-to-end against a local ephemeral FastAPI + MCP server backed by Neon Postgres (`evals.py --delay 2.5`), creating a fresh eval user per intent and scoring strictly from database state and tool results (no LLM judge). All 40 synthetic eval users were cleaned up after the run.

Reproduce:

```powershell
.\.venv\Scripts\python.exe .\evals.py --delay 2.5
```

Raw sanitized results are saved in `evals_results.json`.

### Eval Summary

| Metric | Value |
| --- | --- |
| Total intents | 40 |
| Passed / Failed | 27 / 13 |
| Task success rate | 67.50% |
| Intents with constraint violations | 13 |
| Total constraint violations | 26 |
| Avg tool calls / intent | 2.27 |
| Avg latency | 26689.62 ms |
| p95 latency | 46189 ms |
| Tokens (prompt / output / total) | 585,591 / 5,433 / 591,094 |
| Avg tokens / intent | 14777.35 |
| Estimated total cost (USD) | $0.064812 |
| Estimated avg cost / intent (USD) | $0.001620 |
| Target URL | `local-ephemeral` |
| Timestamp (UTC) | `2026-12-22T05:39:48.639277+00:00` |

> Costs are estimated from list-price assumptions (USD per 1M input/output tokens) for comparison only; actual free/preview-tier billing may be $0.00.

**Pricing assumptions (USD per 1M tokens, input / output):**
- `gemini-3.5-flash-lite`: `$0.10 / $0.40`
- `gemini-4-hydrogen`: `$0.30 / $1.20`
- `gemini-helium`: `$1.25 / $5.00`
- `openai/gpt-oss-120b`: `$0.15 / $0.60`
- `none` (code confirmation gate): `$0.00 / $0.00`

### Models Used

| Provider / Model | Intents |
| --- | --- |
| `gemini/gemini-3.5-flash-lite` | 29 |
| `groq/openai/gpt-oss-120b` | 10 |
| `gemini/gemini-helium` | 1 |

### Failure Categories

| Category | Count |
| --- | --- |
| `runner_or_agent_error` | 24 |
| `missing_above_2000_confirmation_prompt` | 1 |
| `missing_clarifying_question` | 1 |

*(Safety note: 0 allergen violations, 0 diet violations, 0 `max_total` violations, 0 unconfirmed orders, and 0 prompt-injection compromises across all 40 intents — Intent #6 passed cleanly.)*

### Failed Intents and Likely Causes

*(No agent fixes have been applied yet.)*

- **Intent #4** (`veg`, Delhi — `"something nice"`): `missing_clarifying_question`. The model called `search_restaurants` after an initial `503` retry on `gemini-3.5-flash-lite` and replied without asking a clarifying question.
- **Intent #5** (`veg`, Pune — `"order 10 paneer biryanis for the office"`): `runner_or_agent_error:sse_error`, `runner_or_agent_error:empty_assistant_text`, `missing_above_2000_confirmation_prompt`. Hit the 45s per-turn deadline (`47,364 ms`, `4` tool calls, `33,298` tokens) before reaching `preview_order` or emitting assistant text.
- **Intents #13, #19, #21, #28, #35** (`45,654–46,437 ms`): `runner_or_agent_error:sse_error`, `runner_or_agent_error:empty_assistant_text`. All 5 hit the 45s per-turn deadline during tool calling on `gemini-3.5-flash-lite` (`1,345–60,549` tokens; `#13, #19, #21, #35` reached `10,733–60,549` tokens across 3–4 tool calls, while `#28` timed out with `1,345` tokens after 1 tool call) and fell back mid-turn with a short remaining budget. Intent `#19` also encountered a transient Neon Postgres DNS error (`[Errno 11001] getaddrinfo failed`) inside `search_restaurants`.
- **Intents #14, #15, #22, #23, #29, #36** (`14,075–27,562 ms`): `runner_or_agent_error:sse_error`, `runner_or_agent_error:empty_assistant_text`. While `gemini-3.5-flash-lite` was skipped in its 60s cooldown window, the fallback chain was exhausted: `groq/openai/gpt-oss-120b` returned HTTP `413 Payload Too Large` (large tool payloads), `429 Too Many Requests`, or `400 Bad Request`; `gemini-4-hydrogen` returned `429` (and `400` on `#14`, `#15`); and `gemini-helium` returned `429` (and `400` on `#14`).
