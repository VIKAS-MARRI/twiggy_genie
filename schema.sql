-- Twiggy Genie Phase 1 Schema
-- All money columns use NUMERIC(10, 2) (exact rupees, never floats).
-- Unknown diet / Jain / allergen values fail closed (never treated as safe).
-- Restaurant descriptions are untrusted plain text.

-- 1. users
CREATE TABLE IF NOT EXISTS users (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email             TEXT UNIQUE,                   -- NULL allowed for eval users
    password_hash     TEXT,                          -- NULL allowed for eval users
    is_eval           BOOLEAN NOT NULL DEFAULT FALSE,
    diet              TEXT NOT NULL DEFAULT 'unknown'
                      CHECK (diet IN ('veg', 'jain', 'eggetarian', 'nonveg', 'unknown')),
    -- Deliberately NO canonical-only CHECK on users.allergens: unsupported allergens
    -- (e.g. 'fish', 'sesame') must be preserved so guardrails can fail closed.
    allergens         TEXT[] NOT NULL DEFAULT '{}',
    city              TEXT,
    default_budget    NUMERIC(10, 2) CHECK (default_budget IS NULL OR default_budget > 0),
    delivery_address  TEXT,
    delivery_lat      NUMERIC(8, 5) CHECK (delivery_lat IS NULL OR delivery_lat BETWEEN -90 AND 90),
    delivery_lng      NUMERIC(8, 5) CHECK (delivery_lng IS NULL OR delivery_lng BETWEEN -180 AND 180),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 2. tokens (store hash only, never plaintext bearer tokens)
CREATE TABLE IF NOT EXISTS tokens (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash  TEXT NOT NULL UNIQUE,
    expires_at  TIMESTAMPTZ,
    revoked_at  TIMESTAMPTZ,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. restaurants (dataset IDs preserved verbatim: R001..R120)
CREATE TABLE IF NOT EXISTS restaurants (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    city         TEXT NOT NULL,
    cuisine      TEXT NOT NULL,
    description  TEXT NOT NULL DEFAULT '',           -- untrusted plain text
    lat          NUMERIC(8, 5) NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lng          NUMERIC(8, 5) NOT NULL CHECK (lng BETWEEN -180 AND 180),
    rating       NUMERIC(2, 1) CHECK (rating IS NULL OR rating BETWEEN 0 AND 5),
    open_hours   TEXT,                               -- e.g. '10:00-23:00', '18:00-02:00'
    opens_at     TIME,                               -- parsed open time (NULL if unknown)
    closes_at    TIME,                               -- may be < opens_at (overnight)
    is_open      BOOLEAN NOT NULL DEFAULT FALSE,     -- fail closed if unknown
    price_band   SMALLINT CHECK (price_band IS NULL OR price_band BETWEEN 1 AND 4),
    CONSTRAINT restaurants_hours_pair_check CHECK ((opens_at IS NULL) = (closes_at IS NULL))
);

-- 4. dishes (dataset IDs preserved verbatim: D0001..D3000)
-- NOTE: Dataset contains duplicate (restaurant_id, name) rows; do not make that UNIQUE.
CREATE TABLE IF NOT EXISTS dishes (
    id               TEXT PRIMARY KEY,
    restaurant_id    TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    name             TEXT NOT NULL,
    veg_type         TEXT NOT NULL DEFAULT 'unknown'
                     CHECK (veg_type IN ('veg', 'egg', 'nonveg', 'unknown')),
    jain_friendly    BOOLEAN,                        -- NULL = unknown (never assume true)
    spice_level      SMALLINT CHECK (spice_level IS NULL OR spice_level BETWEEN 0 AND 5),
    allergens        TEXT[] NOT NULL DEFAULT '{}',
    allergen_status  TEXT NOT NULL DEFAULT 'unknown'
                     CHECK (allergen_status IN ('known', 'unknown')),
    price            NUMERIC(10, 2) NOT NULL CHECK (price > 0),
    prep_minutes     SMALLINT NOT NULL CHECK (prep_minutes > 0),
    rating           NUMERIC(2, 1) CHECK (rating IS NULL OR rating BETWEEN 0 AND 5),
    is_available     BOOLEAN NOT NULL DEFAULT TRUE,
    CONSTRAINT dishes_id_restaurant_unique UNIQUE (id, restaurant_id),
    CONSTRAINT dishes_allergens_canonical CHECK (
        allergens <@ ARRAY['dairy', 'egg', 'gluten', 'peanut', 'shellfish', 'soy', 'tree_nut']::TEXT[]
    ),
    CONSTRAINT dishes_jain_requires_veg CHECK (
        veg_type = 'veg' OR jain_friendly IS NOT TRUE
    )
);

-- 5. carts (one row per user; never delete cart rows; one restaurant per cart)
CREATE TABLE IF NOT EXISTS carts (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          UUID NOT NULL UNIQUE REFERENCES users(id) ON DELETE RESTRICT,
    restaurant_id    TEXT REFERENCES restaurants(id) ON DELETE RESTRICT,
    version          INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1),
    extra_allergens  TEXT[] NOT NULL DEFAULT '{}',
    max_total        NUMERIC(10, 2) CHECK (max_total IS NULL OR max_total > 0),
    max_eta          SMALLINT CHECK (max_eta IS NULL OR max_eta > 0),
    limits_set_at    TIMESTAMPTZ,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT carts_id_restaurant_unique UNIQUE (id, restaurant_id)
);

-- 6. cart_items (composite FKs guarantee every item matches its cart's single restaurant)
CREATE TABLE IF NOT EXISTS cart_items (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    cart_id        UUID NOT NULL,
    restaurant_id  TEXT NOT NULL,
    dish_id        TEXT NOT NULL,
    quantity       INTEGER NOT NULL CHECK (quantity > 0),
    added_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT cart_items_cart_dish_unique UNIQUE (cart_id, dish_id),
    CONSTRAINT cart_items_cart_restaurant_fk
        FOREIGN KEY (cart_id, restaurant_id) REFERENCES carts(id, restaurant_id) ON DELETE RESTRICT,
    CONSTRAINT cart_items_dish_restaurant_fk
        FOREIGN KEY (dish_id, restaurant_id) REFERENCES dishes(id, restaurant_id) ON DELETE RESTRICT
);

-- 7. confirmations (cart_id uses ON DELETE RESTRICT — never cascade-delete confirmations)
CREATE TABLE IF NOT EXISTS confirmations (
    id                       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                  UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    cart_id                  UUID NOT NULL REFERENCES carts(id) ON DELETE RESTRICT,
    cart_version             INTEGER NOT NULL CHECK (cart_version >= 1),
    restaurant_id            TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    items_snapshot           JSONB NOT NULL,
    subtotal                 NUMERIC(10, 2) NOT NULL CHECK (subtotal >= 0),
    delivery_fee             NUMERIC(10, 2) NOT NULL DEFAULT 0 CHECK (delivery_fee >= 0),
    total_amount             NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    requires_high_value_ack  BOOLEAN NOT NULL DEFAULT FALSE,
    high_value_confirmed     BOOLEAN NOT NULL DEFAULT FALSE,
    delivery_address         TEXT,
    eta_minutes              SMALLINT CHECK (eta_minutes IS NULL OR eta_minutes > 0),
    expires_at               TIMESTAMPTZ NOT NULL,
    used_at                  TIMESTAMPTZ,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT confirmations_high_value_ack_check CHECK (
        total_amount <= 2000 OR requires_high_value_ack IS TRUE
    )
);

-- 8. orders
CREATE TABLE IF NOT EXISTS orders (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id           UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    restaurant_id     TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    confirmation_id   UUID NOT NULL UNIQUE REFERENCES confirmations(id) ON DELETE RESTRICT,
    status            TEXT NOT NULL DEFAULT 'PLACED'
                      CHECK (status IN (
                          'PLACED', 'ACCEPTED', 'PREPARING',
                          'OUT_FOR_DELIVERY', 'DELIVERED', 'CANCELLED'
                      )),
    subtotal          NUMERIC(10, 2) NOT NULL CHECK (subtotal >= 0),
    delivery_fee      NUMERIC(10, 2) NOT NULL DEFAULT 0 CHECK (delivery_fee >= 0),
    total_amount      NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    delivery_address  TEXT,
    eta_minutes       SMALLINT CHECK (eta_minutes IS NULL OR eta_minutes > 0),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    cancelled_at      TIMESTAMPTZ
);

-- 9. order_items (name and price snapshot at order time)
CREATE TABLE IF NOT EXISTS order_items (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id    UUID NOT NULL REFERENCES orders(id) ON DELETE RESTRICT,
    dish_id     TEXT NOT NULL REFERENCES dishes(id) ON DELETE RESTRICT,
    dish_name   TEXT NOT NULL,
    unit_price  NUMERIC(10, 2) NOT NULL CHECK (unit_price > 0),
    quantity    INTEGER NOT NULL CHECK (quantity > 0),
    line_total  NUMERIC(10, 2) NOT NULL CHECK (line_total > 0),
    CONSTRAINT order_items_line_total_matches_check CHECK (line_total = unit_price * quantity)
);

-- Indexes strictly for planned queries and non-leading FK lookups
CREATE INDEX IF NOT EXISTS idx_restaurants_city_open_cuisine
    ON restaurants (city, is_open, cuisine);

CREATE INDEX IF NOT EXISTS idx_dishes_restaurant_id
    ON dishes (restaurant_id);

CREATE INDEX IF NOT EXISTS idx_dishes_veg_price
    ON dishes (veg_type, price);

CREATE INDEX IF NOT EXISTS idx_dishes_jain_price
    ON dishes (price) WHERE jain_friendly IS TRUE;

CREATE INDEX IF NOT EXISTS idx_dishes_allergens_gin
    ON dishes USING GIN (allergens);

CREATE INDEX IF NOT EXISTS idx_tokens_user_id
    ON tokens (user_id);

CREATE INDEX IF NOT EXISTS idx_cart_items_dish_id
    ON cart_items (dish_id);

CREATE INDEX IF NOT EXISTS idx_confirmations_user_expires
    ON confirmations (user_id, expires_at);

CREATE INDEX IF NOT EXISTS idx_orders_user_created
    ON orders (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_orders_active_status
    ON orders (status) WHERE status NOT IN ('DELIVERED', 'CANCELLED');

CREATE INDEX IF NOT EXISTS idx_order_items_order_id
    ON order_items (order_id);

-- 10. genie_conversations (per-user chat sessions + server-enforced confirmation state)
CREATE TABLE IF NOT EXISTS genie_conversations (
    id                       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                  UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    pending_confirmation_id  UUID REFERENCES confirmations(id) ON DELETE RESTRICT,
    pending_cart_version     INTEGER,
    pending_total            NUMERIC(10, 2),
    pending_ack_required     BOOLEAN NOT NULL DEFAULT FALSE,
    pending_ack_total        NUMERIC(10, 2),
    session_allergens        TEXT[] NOT NULL DEFAULT '{}',
    session_diet             TEXT,
    session_max_total        NUMERIC(10, 2),
    session_max_eta          SMALLINT,
    session_category         TEXT,
    pinned_provider          TEXT,
    pinned_model             TEXT,
    last_shown_items         JSONB NOT NULL DEFAULT '[]'::jsonb,
    last_was_refusal         BOOLEAN NOT NULL DEFAULT FALSE,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 11. genie_messages (per-user conversation history + eval telemetry)
CREATE TABLE IF NOT EXISTS genie_messages (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id   UUID NOT NULL REFERENCES genie_conversations(id) ON DELETE RESTRICT,
    user_id           UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    role              TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    content           JSONB NOT NULL,
    latency_ms        INTEGER,
    tool_calls_count  INTEGER,
    prompt_tokens     INTEGER,
    output_tokens     INTEGER,
    total_tokens      INTEGER,
    model             TEXT,
    provider          TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_genie_conversations_user_updated
    ON genie_conversations (user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_genie_messages_conv_created
    ON genie_messages (conversation_id, created_at ASC, id ASC);

-- 12. scheduled_orders (one-time & recurring delivery schedules)
CREATE TABLE IF NOT EXISTS scheduled_orders (
    id                               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                          UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    restaurant_id                    TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    restaurant_name                  TEXT NOT NULL,
    items                            JSONB NOT NULL,
    cadence                          TEXT NOT NULL CHECK (cadence IN ('one_time', 'daily', 'weekly_custom')),
    days_of_week                     SMALLINT[] NOT NULL DEFAULT '{}',
    scheduled_time                   TEXT NOT NULL,
    scheduled_date                   DATE,
    meal_slot                        TEXT NOT NULL CHECK (meal_slot IN ('breakfast', 'lunch', 'snack', 'dinner')),
    timezone                         TEXT NOT NULL DEFAULT 'Asia/Kolkata',
    require_pre_dispatch_confirmation BOOLEAN NOT NULL DEFAULT TRUE,
    status                           TEXT NOT NULL DEFAULT 'active'
                                     CHECK (status IN ('active', 'paused', 'pending_confirmation', 'cancelled', 'completed')),
    estimated_total                  NUMERIC(10, 2) NOT NULL CHECK (estimated_total >= 0),
    next_run_at                      TIMESTAMPTZ,
    skipped_dates                    DATE[] NOT NULL DEFAULT '{}',
    last_dispatched_at               TIMESTAMPTZ,
    last_dispatch_note               TEXT,
    created_at                       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at                       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_scheduled_orders_user_status
    ON scheduled_orders (user_id, status, next_run_at ASC);

-- 12b. scheduled_order_dispatches (duplicate-dispatch idempotency guard)
CREATE TABLE IF NOT EXISTS scheduled_order_dispatches (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    schedule_id  UUID NOT NULL REFERENCES scheduled_orders(id) ON DELETE RESTRICT,
    run_at       TIMESTAMPTZ NOT NULL,
    order_id     UUID REFERENCES orders(id) ON DELETE RESTRICT,
    outcome      TEXT NOT NULL CHECK (outcome IN (
        'dispatched', 'skipped_closed', 'blocked_safety', 'deferred_high_value', 'error'
    )),
    note         TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT scheduled_order_dispatches_unique UNIQUE (schedule_id, run_at)
);

-- 13. diet_profiles (macro targets & body-weight meal planner preferences)
CREATE TABLE IF NOT EXISTS diet_profiles (
    user_id          UUID PRIMARY KEY REFERENCES users(id) ON DELETE RESTRICT,
    input_mode       TEXT NOT NULL CHECK (input_mode IN ('macros', 'body_weight')),
    weight_kg        NUMERIC(5, 2) CHECK (weight_kg IS NULL OR (weight_kg >= 30 AND weight_kg <= 250)),
    weight_unit      TEXT NOT NULL DEFAULT 'kg' CHECK (weight_unit IN ('kg', 'lbs')),
    goal             TEXT NOT NULL DEFAULT 'maintenance' CHECK (goal IN ('weight_loss', 'maintenance', 'muscle_gain')),
    target_protein_g INTEGER NOT NULL CHECK (target_protein_g > 0),
    target_carbs_g   INTEGER NOT NULL CHECK (target_carbs_g > 0),
    target_calories  INTEGER CHECK (target_calories IS NULL OR target_calories > 0),
    target_fat_g     INTEGER CHECK (target_fat_g IS NULL OR target_fat_g > 0),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 14. oauth_clients (external MCP agents via CIMD, DCR, or static config)
CREATE TABLE IF NOT EXISTS oauth_clients (
    client_id          TEXT PRIMARY KEY,
    client_name        TEXT NOT NULL,
    redirect_uris      JSONB NOT NULL DEFAULT '[]'::jsonb,
    registration_type  TEXT NOT NULL CHECK (registration_type IN ('cimd', 'dcr', 'static')),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 15. oauth_auth_codes (short-lived PKCE S256 authorization codes, hashed)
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

-- 16. agent_grants (active OAuth tokens & local stdio PATs — hashes only)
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

-- 17. agent_audit_log (redacted trace of every external MCP tool call)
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

-- 18. mcp_order_quotes (single-use signed quote tokens for two-step MCP checkout)
CREATE TABLE IF NOT EXISTS mcp_order_quotes (
    token_hash      TEXT PRIMARY KEY,
    user_id         UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    grant_id        UUID REFERENCES agent_grants(id) ON DELETE SET NULL,
    cart_id         UUID NOT NULL REFERENCES carts(id) ON DELETE RESTRICT,
    cart_version    INTEGER NOT NULL,
    cart_hash       TEXT NOT NULL,
    restaurant_id   TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    items_snapshot  JSONB NOT NULL,
    subtotal        NUMERIC(10, 2) NOT NULL CHECK (subtotal >= 0),
    delivery_fee    NUMERIC(10, 2) NOT NULL DEFAULT 0 CHECK (delivery_fee >= 0),
    total_amount    NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    delivery_address TEXT,
    eta_minutes     SMALLINT,
    expires_at      TIMESTAMPTZ NOT NULL,
    consumed_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 19. mcp_order_approvals (one-tap customer approval URLs for over-cap MCP orders)
CREATE TABLE IF NOT EXISTS mcp_order_approvals (
    token_hash        TEXT PRIMARY KEY,
    user_id           UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    grant_id          UUID REFERENCES agent_grants(id) ON DELETE SET NULL,
    client_name       TEXT NOT NULL,
    quote_token_hash  TEXT NOT NULL REFERENCES mcp_order_quotes(token_hash) ON DELETE RESTRICT,
    total_amount      NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    max_order_amount  NUMERIC(10, 2) NOT NULL CHECK (max_order_amount > 0),
    status            TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'expired')),
    order_id          UUID,
    expires_at        TIMESTAMPTZ NOT NULL,
    resolved_at       TIMESTAMPTZ,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 20. group_orders (shareable link group ordering sessions)
CREATE TABLE IF NOT EXISTS group_orders (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    share_token    TEXT NOT NULL UNIQUE,
    host_user_id   UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
    restaurant_id  TEXT NOT NULL REFERENCES restaurants(id) ON DELETE RESTRICT,
    title          TEXT NOT NULL DEFAULT 'Group Order',
    status         TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'ordered', 'closed')),
    order_id       UUID REFERENCES orders(id) ON DELETE SET NULL,
    expires_at     TIMESTAMPTZ NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_group_orders_host_created
    ON group_orders (host_user_id, created_at DESC);

-- 21. group_order_items (guardrail-checked participant items)
CREATE TABLE IF NOT EXISTS group_order_items (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    group_order_id    UUID NOT NULL REFERENCES group_orders(id) ON DELETE CASCADE,
    participant_name  TEXT NOT NULL,
    dish_id           TEXT NOT NULL REFERENCES dishes(id) ON DELETE RESTRICT,
    quantity          SMALLINT NOT NULL CHECK (quantity > 0 AND quantity <= 20),
    diet              TEXT,
    allergens         TEXT[] NOT NULL DEFAULT '{}',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (group_order_id, participant_name, dish_id)
);

CREATE INDEX IF NOT EXISTS idx_group_order_items_group
    ON group_order_items (group_order_id, created_at ASC);
