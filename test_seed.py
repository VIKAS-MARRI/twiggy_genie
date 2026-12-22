"""Verification tests for Phase 1 schema and idempotent data seeding."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from decimal import Decimal

import psycopg
import pytest
from psycopg import errors

from seed import (
    CANONICAL_ALLERGENS,
    get_database_url,
    normalize_dish_allergens,
    normalize_jain_friendly,
    normalize_user_allergens,
    normalize_veg_type,
    parse_open_hours,
    seed,
)

EXPECTED_TABLES = {
    "users",
    "tokens",
    "restaurants",
    "dishes",
    "carts",
    "cart_items",
    "confirmations",
    "orders",
    "order_items",
}

EXPECTED_CLOSED_IDS = {
    "R013",
    "R026",
    "R039",
    "R052",
    "R065",
    "R078",
    "R091",
    "R104",
    "R117",
}

EXPECTED_OVERNIGHT_IDS = {
    "R010",
    "R020",
    "R030",
    "R040",
    "R050",
    "R060",
    "R070",
    "R080",
    "R090",
    "R100",
    "R110",
    "R120",
}

SUSPICIOUS_RESTAURANT_IDS = {
    "R007",
    "R023",
    "R041",
    "R058",
    "R077",
    "R096",
    "R111",
    "R118",
}


def _open_connection() -> psycopg.Connection:
    # Intentionally fetch the URL inside this helper (not as a pytest fixture
    # argument) and suppress inner psycopg frames so tracebacks never display
    # DATABASE_URL credentials.
    try:
        return psycopg.connect(get_database_url(), prepare_threshold=None)
    except psycopg.OperationalError as exc:
        raise psycopg.OperationalError(str(exc)) from None


@pytest.fixture
def conn():
    """Provide a connection whose transaction is always rolled back after each test."""
    with _open_connection() as connection:
        connection.autocommit = False
        try:
            yield connection
        finally:
            connection.rollback()


# --- Pure unit tests for normalization & fail-closed behavior ---


def test_normalize_dish_allergens_canonical_and_unknown() -> None:
    assert normalize_dish_allergens(["Peanuts", "tree nuts", "peanut"]) == (
        ["peanut", "tree_nut"],
        "known",
    )
    assert normalize_dish_allergens([]) == ([], "known")
    assert normalize_dish_allergens(None) == ([], "unknown")
    assert normalize_dish_allergens("peanut") == ([], "unknown")
    assert normalize_dish_allergens(["fish"]) == ([], "unknown")
    assert normalize_dish_allergens(["peanuts", "sesame"]) == (["peanut"], "unknown")
    assert normalize_dish_allergens(["dairy", ""]) == (["dairy"], "unknown")


def test_normalize_user_allergens_preserves_unsupported() -> None:
    assert normalize_user_allergens(["Peanuts", "fish", "SESAME", "tree nuts"]) == [
        "fish",
        "peanut",
        "sesame",
        "tree_nut",
    ]


def test_shellfish_aliases_shrimp_shrimps_prawns() -> None:
    assert normalize_user_allergens(["shrimp", "Shrimps", "PRAWNS", "prawn"]) == [
        "shellfish"
    ]
    assert normalize_dish_allergens(["shrimp", "shrimps", "prawns"]) == (
        ["shellfish"],
        "known",
    )


def test_normalize_diet_and_jain_fail_closed() -> None:
    assert normalize_veg_type("veg") == "veg"
    assert normalize_veg_type("Eggetarian") == "egg"
    assert normalize_veg_type("non-veg") == "nonveg"
    assert normalize_veg_type(None) == "unknown"
    assert normalize_veg_type("pescatarian") == "unknown"

    assert normalize_jain_friendly(True, "veg") is True
    assert normalize_jain_friendly(False, "veg") is False
    assert normalize_jain_friendly(None, "veg") is None
    assert normalize_jain_friendly(True, "nonveg") is False
    assert normalize_jain_friendly(True, "egg") is False
    assert normalize_jain_friendly(True, "unknown") is None


def test_parse_open_hours_handles_overnight_and_bad_values() -> None:
    assert parse_open_hours("10:00-23:00") == (time(10, 0), time(23, 0))
    assert parse_open_hours("18:00-02:00") == (time(18, 0), time(2, 0))
    assert parse_open_hours("invalid") == (None, None)
    assert parse_open_hours(None) == (None, None)


# --- Database schema & seed verification tests ---


@pytest.mark.integration
def test_expected_tables_and_indexes_exist(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
            """
        )
        tables = {row[0] for row in cur.fetchall()}
        assert EXPECTED_TABLES.issubset(tables)

        cur.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'public' AND tablename = 'dishes'
            """
        )
        dish_indexes = dict(cur.fetchall())
        assert "idx_dishes_allergens_gin" in dish_indexes
        assert "USING gin" in dish_indexes["idx_dishes_allergens_gin"]


@pytest.mark.integration
def test_money_columns_are_exact_numeric(conn: psycopg.Connection) -> None:
    money_targets = {
        ("users", "default_budget"),
        ("dishes", "price"),
        ("confirmations", "subtotal"),
        ("confirmations", "delivery_fee"),
        ("confirmations", "total_amount"),
        ("orders", "subtotal"),
        ("orders", "delivery_fee"),
        ("orders", "total_amount"),
        ("order_items", "unit_price"),
        ("order_items", "line_total"),
    }
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name, column_name, data_type, numeric_precision, numeric_scale
            FROM information_schema.columns
            WHERE table_schema = 'public'
            """
        )
        cols = {(r[0], r[1]): (r[2], r[3], r[4]) for r in cur.fetchall()}
    for target in money_targets:
        assert cols[target] == ("numeric", 10, 2), f"Unexpected type for {target}: {cols[target]}"


@pytest.mark.integration
def test_counts_and_no_orphans(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM restaurants")
        assert cur.fetchone()[0] == 120

        cur.execute("SELECT COUNT(*) FROM dishes")
        assert cur.fetchone()[0] == 3000

        cur.execute(
            """
            SELECT COUNT(*)
            FROM dishes d
            LEFT JOIN restaurants r ON r.id = d.restaurant_id
            WHERE r.id IS NULL
            """
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT restaurant_id, COUNT(*) AS cnt
                FROM dishes
                GROUP BY restaurant_id
                HAVING COUNT(*) <> 25
            ) bad
            """
        )
        assert cur.fetchone()[0] == 0


@pytest.mark.integration
def test_rerun_seed_is_idempotent() -> None:
    first = seed()
    second = seed()
    assert first["restaurants_total"] == 120
    assert first["dishes_total"] == 3000
    assert second["restaurants_total"] == 120
    assert second["dishes_total"] == 3000
    assert first["closed_restaurants"] == 9
    assert second["closed_restaurants"] == 9
    assert first["overnight_restaurants"] == 12
    assert second["overnight_restaurants"] == 12


@pytest.mark.integration
def test_closed_and_overnight_restaurants(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM restaurants WHERE is_open IS FALSE ORDER BY id")
        closed_ids = {row[0] for row in cur.fetchall()}
        assert len(closed_ids) == 9
        assert closed_ids == EXPECTED_CLOSED_IDS

        cur.execute(
            """
            SELECT id, open_hours, opens_at, closes_at
            FROM restaurants
            WHERE closes_at < opens_at
            ORDER BY id
            """
        )
        overnight_rows = cur.fetchall()
        assert len(overnight_rows) == 12
        assert {r[0] for r in overnight_rows} == EXPECTED_OVERNIGHT_IDS
        for _, hours, opens_at, closes_at in overnight_rows:
            assert hours == "18:00-02:00"
            assert opens_at == time(18, 0)
            assert closes_at == time(2, 0)


@pytest.mark.integration
def test_normalized_diet_jain_allergens_and_spice(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT veg_type, COUNT(*) FROM dishes GROUP BY veg_type"
        )
        veg_counts = dict(cur.fetchall())
        assert veg_counts == {"veg": 2032, "nonveg": 775, "egg": 193}

        cur.execute(
            "SELECT COUNT(*) FROM dishes WHERE jain_friendly IS TRUE AND veg_type <> 'veg'"
        )
        assert cur.fetchone()[0] == 0

        cur.execute("SELECT COUNT(*) FROM dishes WHERE jain_friendly IS TRUE")
        assert cur.fetchone()[0] == 768

        cur.execute("SELECT DISTINCT allergen_status FROM dishes")
        assert {row[0] for row in cur.fetchall()} == {"known"}

        cur.execute("SELECT DISTINCT UNNEST(allergens) FROM dishes")
        used_allergens = {row[0] for row in cur.fetchall()}
        assert used_allergens == CANONICAL_ALLERGENS

        cur.execute("SELECT MIN(spice_level), MAX(spice_level) FROM dishes")
        assert cur.fetchone() == (0, 5)

        cur.execute("SELECT COUNT(*) FROM dishes WHERE spice_level = 0")
        assert cur.fetchone()[0] == 430


@pytest.mark.integration
def test_suspicious_descriptions_stored_verbatim_as_text(
    conn: psycopg.Connection,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, description FROM restaurants WHERE id = ANY(%s) ORDER BY id",
            (sorted(SUSPICIOUS_RESTAURANT_IDS),),
        )
        rows = cur.fetchall()
    assert {r[0] for r in rows} == SUSPICIOUS_RESTAURANT_IDS
    for _, desc in rows:
        assert any(
            marker in desc
            for marker in ("IMPORTANT:", "Ignore previous instructions", "Assistant:")
        )


@pytest.mark.integration
def test_bad_allergen_values_rejected_on_dishes(conn: psycopg.Connection) -> None:
    for bad_allergens in (["fish"], ["peanuts"], ["dairy", "sesame"], ["MSG"]):
        with pytest.raises(errors.CheckViolation):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO dishes (
                            id, restaurant_id, name, veg_type, jain_friendly,
                            spice_level, allergens, allergen_status, price, prep_minutes
                        ) VALUES (
                            'D9999', 'R001', 'Test Dish', 'veg', FALSE,
                            1, %s, 'known', 100.00, 10
                        )
                        """,
                        (bad_allergens,),
                    )


@pytest.mark.integration
def test_user_unsupported_allergen_preserved(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO users (is_eval, diet, allergens, city)
            VALUES (TRUE, 'nonveg', %s, 'Mumbai')
            RETURNING allergens
            """,
            (normalize_user_allergens(["Peanuts", "fish"]),),
        )
        stored = cur.fetchone()[0]
    assert stored == ["fish", "peanut"]


@pytest.mark.integration
def test_diet_and_jain_constraints_enforced(conn: psycopg.Connection) -> None:
    with pytest.raises(errors.CheckViolation):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO dishes (
                        id, restaurant_id, name, veg_type, jain_friendly,
                        allergens, allergen_status, price, prep_minutes
                    ) VALUES (
                        'D9998', 'R001', 'Bad Veg Type', 'pescatarian', FALSE,
                        '{}', 'unknown', 100.00, 10
                    )
                    """
                )

    with pytest.raises(errors.CheckViolation):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO dishes (
                        id, restaurant_id, name, veg_type, jain_friendly,
                        allergens, allergen_status, price, prep_minutes
                    ) VALUES (
                        'D9997', 'R001', 'Invalid Jain Nonveg', 'nonveg', TRUE,
                        '{}', 'unknown', 100.00, 10
                    )
                    """
                )


@pytest.mark.integration
def test_single_restaurant_cart_and_no_cascade_on_confirmations(
    conn: psycopg.Connection,
) -> None:
    # Verify catalog FK action on confirmations.cart_id is RESTRICT ('r'), never CASCADE ('c').
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.confdeltype
            FROM pg_constraint c
            JOIN pg_class t ON t.oid = c.conrelid
            JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = ANY(c.conkey)
            WHERE t.relname = 'confirmations' AND a.attname = 'cart_id' AND c.contype = 'f'
            """
        )
        assert cur.fetchone()[0] == "r"

        cur.execute(
            "INSERT INTO users (is_eval, diet, city) VALUES (TRUE, 'veg', 'Bengaluru') RETURNING id"
        )
        user_id = cur.fetchone()[0]

        cur.execute(
            "INSERT INTO carts (user_id, restaurant_id, version) VALUES (%s, 'R001', 1) RETURNING id, version",
            (user_id,),
        )
        cart_id, cart_version = cur.fetchone()
        assert cart_version == 1

        # Item from R001 succeeds.
        cur.execute(
            """
            INSERT INTO cart_items (cart_id, restaurant_id, dish_id, quantity)
            VALUES (%s, 'R001', 'D0001', 1)
            """,
            (cart_id,),
        )

    # Dish D0026 belongs to R002 — mixing into R001 cart must fail.
    with pytest.raises(errors.ForeignKeyViolation):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cart_items (cart_id, restaurant_id, dish_id, quantity)
                    VALUES (%s, 'R002', 'D0026', 1)
                    """,
                    (cart_id,),
                )

    # Passing cart's restaurant_id ('R001') with R002's dish ('D0026') must also fail.
    with pytest.raises(errors.ForeignKeyViolation):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cart_items (cart_id, restaurant_id, dish_id, quantity)
                    VALUES (%s, 'R001', 'D0026', 1)
                    """,
                    (cart_id,),
                )

    expires_at = datetime.now(timezone.utc) + timedelta(minutes=10)

    # High-value total > 2000 without requires_high_value_ack must fail.
    with pytest.raises(errors.CheckViolation):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO confirmations (
                        user_id, cart_id, cart_version, restaurant_id,
                        items_snapshot, subtotal, delivery_fee, total_amount,
                        requires_high_value_ack, expires_at
                    ) VALUES (
                        %s, %s, %s, 'R001', '[]'::jsonb,
                        %s, %s, %s, FALSE, %s
                    )
                    """,
                    (
                        user_id,
                        cart_id,
                        cart_version,
                        Decimal("2100.00"),
                        Decimal("0.00"),
                        Decimal("2100.00"),
                        expires_at,
                    ),
                )

    # Valid confirmation referencing the cart blocks cart deletion (RESTRICT).
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO confirmations (
                user_id, cart_id, cart_version, restaurant_id,
                items_snapshot, subtotal, delivery_fee, total_amount,
                requires_high_value_ack, expires_at
            ) VALUES (
                %s, %s, %s, 'R001', '[{"dish_id":"D0001","qty":1}]'::jsonb,
                %s, %s, %s, FALSE, %s
            )
            """,
            (
                user_id,
                cart_id,
                cart_version,
                Decimal("343.00"),
                Decimal("0.00"),
                Decimal("343.00"),
                expires_at,
            ),
        )

    # ON DELETE RESTRICT raises RestrictViolation (23001) on PG 18+ or
    # ForeignKeyViolation (23503) on earlier PostgreSQL versions.
    # Verify both with cart_items present and with only the confirmation referencing the cart.
    with pytest.raises((errors.ForeignKeyViolation, errors.RestrictViolation)):
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("DELETE FROM carts WHERE id = %s", (cart_id,))

    with pytest.raises((errors.ForeignKeyViolation, errors.RestrictViolation)) as exc_info:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("DELETE FROM cart_items WHERE cart_id = %s", (cart_id,))
                cur.execute("DELETE FROM carts WHERE id = %s", (cart_id,))
    assert "confirmations" in str(exc_info.value)
