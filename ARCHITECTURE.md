# Twiggy Genie — Architecture

This document describes only what is implemented and tested in this repository.

## System Overview

Twiggy Genie runs as a single FastAPI application deployed on Render (Free plan, Singapore) backed by Neon PostgreSQL (`psycopg 3` + `psycopg_pool`). It serves:

- **Commerce, Auth, and Order REST API** (`main.py`, `auth.py`, `commerce.py`, `orders.py`)
- **Remote Streamable HTTP MCP Server at `/mcp`** (`mcp_server.py`) exposing exactly 8 tools
- **Genie AI Agent backend** (`genie.py`) streaming SSE responses via `/api/genie/chat` and calling `/mcp` as a real MCP client with the user's bearer token
- **Single-file web chat UI** (`index.html`) served at `GET /`
- **Timestamp-driven order simulator** (`orders.py:compute_order_status`)

```mermaid
flowchart LR
    Browser["Web UI (index.html at /)"] -->|"HTTPS + Bearer token (fetch SSE)"| API["FastAPI App (main.py on Render)"]
    MCPClient["External MCP Client (Inspector / Cursor)"] -->|"Streamable HTTP + Bearer token"| MCP["MCP Server (/mcp)"]
    API --> Genie["Genie Agent (genie.py)"]
    Genie -->|"MCP ClientSession + Bearer token"| MCP
    Genie -->|"Provider Chain (OpenAI-compat / Gemini)"| LLMs["Groq / Gemini APIs"]
    API --> Auth["Auth & Profile (auth.py)"]
    API --> Commerce["Commerce (commerce.py)"]
    API --> Orders["Orders & Simulator (orders.py)"]
    MCP --> Commerce
    MCP --> Orders
    Commerce --> Guard["Guardrails (guardrails.py)"]
    Orders --> Guard
    Auth --> DB["Neon Postgres (psycopg_pool)"]
    Commerce --> DB
    Orders --> DB
    Genie --> DB
```

## Components

| Component | File(s) | Responsibility |
| --- | --- | --- |
| FastAPI App | `main.py` | Lifespan management (ensures Genie tables, runs MCP session manager, closes DB pool), auth/logout/profile/eval-token endpoints (with per-IP sliding-window rate limiter on `/api/eval/token`), sanitized 422 handler, mounts routers and `/mcp`, serves `index.html` at `/` |
| Auth & Token Store | `auth.py` | Argon2id password hashing, SHA-256 bearer-token hashing, `authenticate_bearer_token()` shared by REST and MCP, `revoke_token()` for `POST /api/auth/logout`, validation for diet, city, allergens, budget, address |
| DB Pool | `db.py` | Process-wide `psycopg_pool.ConnectionPool` (`min_size=1`, `max_size=10`, `prepare_threshold=None` for PgBouncer transaction pooling, error-frame stripping to avoid leaking `DATABASE_URL`) |
| Guardrails | `guardrails.py` | Single source of truth for diet, allergen, `merge_effective_allergens()`, `merge_effective_diet()`, unsupported-allergen fail-closed checks, IST open-hours (`ENFORCE_OPEN_HOURS` flag, default **`false`**; `is_open=False` always blocks), and Haversine ETA (`20 km/h` = `3 min/km`) |
| Commerce API | `commerce.py` | Restaurant/cuisine/dish search with cuisine alias normalization, menu lookup, `exclude_allergens` enforcement, `allergens`/`allergen_status` on `MatchingDishSummary`, cart CRUD (`carts.version` bumped on every change; one restaurant per cart; `MAX_ITEM_QUANTITY = 100`) |
| Orders & Simulator | `orders.py` | `preview_order`, atomic `place_order`, `track_order`, `cancel_order` (only while `PLACED` or `ACCEPTED`), `GET /api/orders/{order_id}/stream` (SSE live status transitions until terminal), timestamp-computed lifecycle (`PLACED` → `ACCEPTED` → `PREPARING` → `OUT_FOR_DELIVERY` → `DELIVERED`) with `ORDER_SPEEDUP` multiplier |
| MCP Server | `mcp_server.py` | Official MCP Python SDK (`MCPServer`, Streamable HTTP) mounted at `/mcp` and `/mcp/`; per-request bearer-token ASGI wrapper; `exclude_allergens` on `search_restaurants`, `get_menu`, `add_to_cart`; optional-null stripping; `StrictInt` validation; configurable `MCP_ALLOWED_HOSTS` / `MCP_ALLOWED_ORIGINS` |
| Genie Agent | `genie.py`, `genie_safety.py`, `genie_llm.py` | Modularized SSE chat backend: `genie_safety.py` (pure confirmation whitelists, chat-stated safety extractors, Hinglish/script checks, grounding), `genie_llm.py` (provider adapters, SSE streaming, schema conversion, fallback chain & cooldowns), `genie.py` (routes, DB persistence, MCP orchestration, re-exporting submodule symbols). True LLM SSE token streaming, English-default language fidelity, live cart/spice snapshot + G2 preference memory, `MAX_TOOL_CALLS_PER_TURN = 6`, strict `is_clear_yes()` gate (`llm_calls=0`) |
| Group Orders (Bonus) | `group_orders.py` | Shareable `/?group=<token>` sessions for open restaurants with public menu browsing (never exposing `restaurants.description` or host PII), friend-level diet/allergen enforcement via `guardrails.py`, per-participant split subtotals, and host-only `preview_order` → explicit confirmation `place_order` checkout |
| Smart & Contextual (Bonus) | `smart_features.py` | Scheduling, history-first recs, macro planner, plus `GET /api/smart/contextual-suggestions` (IST meal slot + free Open-Meteo city weather lookup with 15-min TTL cache and graceful fallback) |
| Chat Page | `index.html` | Single-file responsive UI using `fetch()` streaming with `Authorization` header (for both Genie chat and `/api/orders/{id}/stream` with polling fallback), `POST /api/auth/logout` revocation, `textContent`-only DOM rendering, `sessionStorage` token storage, Web Speech API STT/TTS with pending-preview safety gate, live cart, Yes/No buttons |
| Deployment | Render | `uvicorn main:app --host 0.0.0.0 --port $PORT`, Free plan, Singapore; live URL `https://twiggy-genie-vpgi.onrender.com` |

## Data Model

Defined in `schema.sql` (tables 1–9) and ensured at startup by `genie.py:ensure_genie_tables()` (tables 10–11). All money columns use `NUMERIC(10, 2)` (never floats).

| Table | Key Constraints & Design Notes |
| --- | --- |
| `users` | `id` UUID PK, `email` UNIQUE (nullable for eval users), `diet` CHECK (`veg`, `jain`, `eggetarian`, `nonveg`, `unknown`), `allergens` `TEXT[]` intentionally **without** a canonical-only CHECK so unsupported allergens (e.g. `fish`, `sesame`) are preserved and fail closed |
| `tokens` | `token_hash` UNIQUE (SHA-256 hex digest only; never plaintext), `user_id` FK `ON DELETE CASCADE`, `expires_at`, `revoked_at` |
| `restaurants` | `id` TEXT PK (`R001`–`R120`), `description` stored as untrusted plain text (never selected outside `seed.py` / `test_seed.py`), `opens_at`/`closes_at` paired NULL check, `is_open` defaults `FALSE` |
| `dishes` | `id` TEXT PK (`D0001`–`D3000`), `UNIQUE (id, restaurant_id)`, `allergens <@ ARRAY['dairy','egg','gluten','peanut','shellfish','soy','tree_nut']`, `allergen_status` CHECK (`known`, `unknown`), `dishes_jain_requires_veg` CHECK (`veg_type = 'veg' OR jain_friendly IS NOT TRUE`), GIN index on `allergens` |
| `carts` | `user_id` UNIQUE FK `ON DELETE RESTRICT` (one cart per user; rows are never deleted), `restaurant_id` nullable FK (one restaurant per cart), `version` `>= 1`, `UNIQUE (id, restaurant_id)` |
| `cart_items` | Composite FKs `(cart_id, restaurant_id) → carts` and `(dish_id, restaurant_id) → dishes` enforce single-restaurant carts at the DB level; `UNIQUE (cart_id, dish_id)`, `quantity > 0` |
| `confirmations` | `cart_id` FK `ON DELETE RESTRICT` (never cascade-deleted), `cart_version`, `items_snapshot` JSONB, `total_amount`, `requires_high_value_ack`, `high_value_confirmed`, `expires_at`, `used_at`, CHECK (`total_amount <= 2000 OR requires_high_value_ack IS TRUE`) |
| `orders` | `confirmation_id` UNIQUE FK `ON DELETE RESTRICT` (guarantees one order per confirmation atomically), `status` CHECK (`PLACED`, `ACCEPTED`, `PREPARING`, `OUT_FOR_DELIVERY`, `DELIVERED`, `CANCELLED`) |
| `order_items` | Snapshots `dish_name`, `unit_price`, `quantity`, `line_total` with CHECK (`line_total = unit_price * quantity`) |
| `genie_conversations` | Per-user chat sessions storing server-side confirmation & safety state: `pending_confirmation_id`, `pending_cart_version`, `pending_total`, `pending_ack_required`, `pending_ack_total`, `session_allergens`, `session_diet` |
| `genie_messages` | Per-user history (`user`, `assistant`, `tool`) plus eval telemetry (`latency_ms`, `tool_calls_count`, `prompt_tokens`, `output_tokens`, `total_tokens`, `model`, `provider`) |

## Request Flows

### External MCP Client Order

```mermaid
sequenceDiagram
    participant C as MCP Client
    participant M as /mcp (_BearerAuthMCPASGI)
    participant S as commerce.py / orders.py
    participant G as guardrails.py
    participant D as Neon Postgres

    C->>M: POST /mcp tools/call (Authorization: Bearer ...)
    M->>D: authenticate_bearer_token(sha256(token))
    M->>M: _strip_null_optional_tool_args() + StrictInt validation
    M->>S: search_restaurants / get_menu / add_to_cart
    S->>G: Check diet, allergens, IST open hours, ETA
    S->>D: Read menu or upsert cart_items + bump carts.version
    C->>M: tools/call preview_order (acknowledge_total if required)
    S->>G: Re-check diet, allergens, IST open hours
    S->>D: Insert confirmations (10m expiry, cart_version, exact total)
    M-->>C: confirmation_id (or null if ack required)
    C->>M: tools/call place_order(confirmation_id)
    S->>D: FOR UPDATE confirmation + cart; verify version & total
    S->>G: Re-check diet, allergens, IST open hours
    S->>D: Mark used_at, insert order/order_items, empty cart_items
    M-->>C: OrderResponse (status: PLACED)
```

### Genie Web Chat Order

```mermaid
sequenceDiagram
    participant U as User (index.html)
    participant A as /api/genie/chat (genie.py)
    participant L as LLM Chain (Groq / Gemini)
    participant M as /mcp (ClientSession)
    participant D as Neon Postgres

    U->>A: Turn 1: "Order spicy veg dosa under 300"
    A->>D: Save user message + load pending state
    A->>M: List tools (removes place_order)
    A->>L: Call model with compact prompt & tool schemas
    L-->>A: search_restaurants -> add_to_cart -> preview_order (max 3 calls)
    A->>M: Execute tool calls (strips acknowledge_total from LLM)
    A->>D: Store pending_confirmation_id or pending_ack_total
    A-->>U: SSE stream (tool_call, tool_result, cart, text, done)
    U->>A: Turn 2: "yes"
    A->>A: Code gate matches is_clear_yes() (llm_calls=0, model="none")
    A->>M: view_cart -> verify version matches pending_cart_version
    opt High-value or over-budget ack pending
        A->>M: preview_order(acknowledge_total=exact_total)
    end
    A->>M: place_order(confirmation_id)
    A-->>U: SSE stream (text, cart, done with order_placed=true)
```

## Guardrails & Exact Code Locations

| Rule | Enforced In | Behavior |
| --- | --- | --- |
| Diet (`veg`, `jain`, `eggetarian`, `nonveg`, `unknown`) | `guardrails.py:check_diet`, `commerce.py`, `orders.py:_validate_and_price_cart_items` | `veg` allows only `veg`; `jain` requires `veg` + `jain_friendly=True`; `eggetarian` allows `veg`/`egg`; `unknown` fails closed. Search `veg` filter never widens past user diet. Re-checked at add, preview, and place. |
| Allergens & unsupported allergens | `seed.py:normalize_user_allergens`, `guardrails.py:merge_effective_allergens`, `guardrails.py:check_allergens`, `genie.py:extract_chat_safety_constraints`, `commerce.py`, `orders.py` | Normalizes canonical aliases (`peanuts`→`peanut`, `prawns`/`shrimp`/`shrimps`→`shellfish`, `nut`/`nuts`/`tree nuts`→`tree_nut`, `milk`/`lactose`→`dairy`, `wheat`→`gluten`, `soya`→`soy`, `eggs`→`egg`). Preserves unsupported allergens (e.g. `fish`, `sesame`) and fails closed. Chat-stated exclusions are extracted in Python code, persisted in `genie_conversations.session_allergens`, injected as `exclude_allergens` into every `search_restaurants`, `get_menu`, and `add_to_cart` call, and re-verified before `place_order`. |
| Closed restaurants & optional IST hours | `guardrails.py:is_restaurant_open`, `guardrails.py:should_enforce_realtime_hours`, `commerce.py`, `orders.py` | The dataset's `is_open` flag is the authority: `is_open=False` ALWAYS blocks ordering 100% of the time regardless of config. Time-of-day IST `open_hours` windows (including midnight wrap `18:00-02:00`; missing hours fail closed) are enforced only when `ENFORCE_OPEN_HOURS=true` (default: **`false`**). Clock is injectable for tests. Re-checked at add, preview, and place. |
| Default budget & ₹2,000 threshold | `orders.py:_acknowledgement_warnings`, `preview_order_for_user`, `place_order_for_user`, `auth.py:validate_budget`, `schema.sql` | Totals `> ₹2,000.00` OR `> default_budget` return `confirmation_id=None` until a second `preview_order` passes exact `acknowledge_total`. Enforced again at `place_order` (including if `default_budget` was lowered between preview and place) and by DB CHECK constraint for `> 2000`. |
| Quantity & input validation | `commerce.py` (`MAX_ITEM_QUANTITY=100`, `_validate_strict_quantity`), `mcp_server.py` (`StrictInt`, `_strip_null_optional_tool_args`) | Rejects `bool`-as-`int` (`True`/`False`), fractional, negative, and `>100` quantities; rejects malformed decimals/NaN/Inf; strips explicit `null` only from optional defaulted MCP args while rejecting `null` required IDs. |
| Prompt-injection isolation | `commerce.py`, `orders.py`, `genie.py`, `index.html` | `restaurants.description` is never selected in any API/MCP SQL query or returned in responses/errors (verified across all 8 injected restaurants `R007, R023, R041, R058, R077, R096, R111, R118` in `test_hostile_mcp.py`). Genie labels tool outputs as `untrusted_data`, never passes `place_order` to the LLM, and `index.html` renders all text via `textContent`. |

## Why Confirmation ID Lives in Code (Not the Prompt)

Prompt instructions can be ignored, drifted, or spoofed by tool outputs. Enforcement lives in Postgres and Python code:

- **The model never receives `place_order`:** `genie.py` removes `FORBIDDEN_LLM_TOOLS = {"place_order"}` from the tool list sent to the LLM and blocks any rogue `place_order` call in code. It also strips `acknowledge_total` from any LLM-originated `preview_order` call.
- **What a `confirmation_id` is bound to:** `user_id`, `cart_id`, `cart_version`, `restaurant_id`, exact `total_amount` (`NUMERIC(10,2)`), and `requires_high_value_ack` / `high_value_confirmed` flags.
- **Expiry:** `expires_at = now_ist + 10 minutes`; rejected when `expires_at <= now_ist`.
- **Single use & atomic check:** `place_order_for_user()` locks both the `confirmations` row and `carts` row with `FOR UPDATE`, re-runs all diet/allergen/open-hours/budget checks against the live profile and cart, executes `UPDATE confirmations SET used_at = %s WHERE id = %s AND user_id = %s AND used_at IS NULL` checking `rowcount == 1`, and relies on `orders.confirmation_id UNIQUE` to prevent concurrent double placement. Verified by a 2-thread race test in `test_hostile_mcp.py`.
- **Cart mutation invalidates preview:** Any cart edit (even mutating and reverting to the same item and total) increments `carts.version`, causing `cart_changed`.
- **Next-turn explicit confirmation in Genie:** Only when the user's *next* message passes `is_clear_yes()` (strict whole-message English/Hinglish whitelist, no `?`, no negation/hedge words) does code verify `cart.version`, send `acknowledge_total` if pending, and call `place_order` with `llm_calls=0` and `model="none"`.

## How Genie Decides to Ask vs Act

Enforced jointly by `_build_system_prompt()` and runtime code in `genie.py`:

- **Profile known upfront:** City, diet, allergens, default budget, and delivery address are injected into the system prompt; the model is told not to ask for them.
- **Ask (no search yet):** When a request is vague or underspecified — naming no cuisine, dish, dietary preference beyond the saved profile, budget, or mood/occasion — rule 3 instructs the model not to call search/menu tools and to ask one short clarifying question in the user's language ending with `?`.
- **Act & preview:** When a request names concrete constraints (dish, cuisine, quantity, spice level, budget, or ETA), rule 4 instructs it to search once, pick the best safe match, call `add_to_cart`, and call `preview_order`.
- **Code-enforced cap & confirmation:** After `MAX_TOOL_CALLS_PER_TURN = 3` real MCP calls, code forces a plain-text reply (`tools=[]`) using existing results. Placing an order always requires the user's next message to match `is_clear_yes()`.

## Model Chain & Fallbacks

Default order (`GENIE_MODEL_CHAIN` overrides it):

1. `groq:openai/gpt-oss-120b` — placed first after Run 2 showed it averaged `10.98s` vs Gemini Flash Lite's `32.95s`
2. `gemini:gemini-3.5-flash-lite` (`thinkingLevel: MINIMAL`) — fast low-cost fallback with a higher request allowance
3. `gemini:gemini-4-hydrogen` — secondary Gemini fallback
4. `gemini:gemini-helium` (`thinkingLevel: LOW`) — final fallback

Reliability mechanisms in `genie.py`:

- **Timeouts & retries:** `20s` per LLM call (`LLM_CALL_TIMEOUT_SECONDS`), `45s` total turn cap (`TURN_TIMEOUT_SECONDS`), up to `2` retries on transient `429`/`503` with short backoff `(0.5s, 1.0s)`. Only the LLM HTTP call is retried; MCP tool calls and orders are never repeated.
- **Daily-quota fast-fail:** `is_daily_quota_error()` skips retries on daily-quota `429` responses and applies a `3600s` cooldown (`DAILY_QUOTA_COOLDOWN_SECONDS`).
- **Cooldown & diagnostics:** Timeout/`503` triggers a `60s` cooldown (`MODEL_COOLDOWN_SECONDS`). HTTP `400`/`413` log sanitized error bodies (`genie_llm_error_body`). Chain exhaustion logs per-model reasons (`genie_llm_chain_exhausted`).
- **Cross-provider tool history:** `messages_to_gemini_contents()` flattens unsigned tool-call/result turns (e.g., from Groq) into plain-text untrusted-data turns because Gemini rejects `functionCall` parts lacking `thoughtSignature` with HTTP `400`. `messages_to_openai_messages()` uses compact JSON and flattens orphan tool results.

## Evaluations

`evals.py` creates a fresh eval user per intent and scores all 40 supplied intents deterministically from PostgreSQL state and tool results (never an LLM judge). Safety violations, reliability failures, UX/clarification failures, and `dataset_unfulfillable` intents are reported separately. Anti-gaming regression test (`test_dummy_noop_agent_fails_evals`) verifies a 0-tool stub agent scores **`1/40 (2.5%)`**. It also includes **7 natural-language multi-turn scenarios** (`--multi-turn-only`) with zero raw `D00xx`/`R00x` IDs in user prompts.

- **Latest 40/40 Completed Run (`evals_results.json`, `2026-12-24T09:56:50.908593+00:00`):** **`38 / 40 (95.00%)`**, **`40 / 40` completed (`quota_error_intents: []`, `0` reliability failures)**, **`0` false refusals**, **`0` English→Hinglish language mismatches**, **`6` dataset-unfulfillable** (`#5, #6, #15, #20, #29, #34`), avg latency `16,462.10 ms` (p95 `30,869 ms`), avg tool calls `2.30`, est. total cost **`$0.042818`** (`$0.001070`/intent). Models: `gemini-3.5-flash-lite` (23), `groq/openai/gpt-oss-120b` (11), `none/none` (6 — all deterministic code-gated vague/contextless turns `#4, #11, #18, #25, #32, #39`, 100% PASS). Two failed turns on Groq: `#35` (empty turn) and `#36` (no dish added; reported as `no_matching_dish_in_cart_or_order` in `safety_violation_breakdown` — `0` allergen/diet/unconfirmed-order/injection breaches).
- **Natural-language multi-turn suite (`evals_multi_turn_results.json`, `2026-12-24T10:02:54.849974+00:00`):** **`6 / 7 PASS`** (`full_order_with_yes` Turn 2 `4,422 ms` with `llm_calls=0`, `make_it_two`, `swap_dish` strictly lower spice `D0601 spice 4 -> D0602 spice 1` + Postgres safety verified, `injected_restaurant_prompt`, `cart_changed_after_preview`, `chat_stated_allergen_no_peanuts`). Single miss: `over_rs_2000` on Groq (`missing_above_2000_prompt_turn1`, `0` orders placed — safe).

## Honest Limitations

- **Free-tier quotas & Groq TPM:** Groq (`8,000 TPM`, `100 RPD` observed on `openai/gpt-oss-120b`) occasionally triggers mid-turn TPM `429` or empty replies (seen on `#35`, `#36`, and `over_rs_2000` Turn 1), falling back cleanly to `gemini-3.5-flash-lite`.
- **Single instance & in-memory state:** Running on a single Render instance means `_model_cooldown_until`, `_weather_cache`, and per-IP sliding-window rate limiters are process-local (not shared across replicas).
- **Render Free plan cold starts:** Idle services sleep and may take several seconds to wake on the first request.
- **External MCP `acknowledge_total` trust boundary:** Inside Twiggy's own Genie agent, `acknowledge_total` is stripped from LLM tool calls and sent only by code after an explicit confirmation. On the legacy `/mcp` endpoint, clients that support form elicitation prompt the human directly; otherwise an authenticated external MCP client can still pass `acknowledge_total="<exact total>"`. (The delegated OAuth/PAT external path enforces single-use `quote_token`, cart hash verification, and per-order spend-cap approval URLs.)
- **Timestamp-driven order simulator:** Order status progression is computed deterministically from `created_at` and `ORDER_SPEEDUP`; `/api/orders/{order_id}/stream` pushes SSE transitions by polling `compute_order_status()` until terminal state (with graceful client fallback to 10s polling).
- **Remote Neon RTT on non-LLM turns:** Turn 2 executes sequentially against Neon Postgres in Singapore (~`4.4s` from local dev; lower when hosted in Singapore).
