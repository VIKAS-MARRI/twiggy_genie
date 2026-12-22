"""Idempotent Phase 1 schema loader and dataset seeder for Twiggy Genie.

Reads DATABASE_URL_UNPOOLED (preferred for DDL) or DATABASE_URL from .env.
Never prints credentials or untrusted description contents.
"""

from __future__ import annotations

import json
import os
import re
from datetime import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "twiggy_genie_v1"
SCHEMA_PATH = BASE_DIR / "schema.sql"
ENV_PATH = BASE_DIR / ".env"

CANONICAL_ALLERGENS: frozenset[str] = frozenset(
    {"dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"}
)

ALLERGEN_ALIASES: dict[str, str] = {
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "egg": "egg",
    "eggs": "egg",
    "gluten": "gluten",
    "wheat": "gluten",
    "peanut": "peanut",
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "moongfali": "peanut",
    "mungfali": "peanut",
    "shellfish": "shellfish",
    "crustacean": "shellfish",
    "crustaceans": "shellfish",
    "prawn": "shellfish",
    "prawns": "shellfish",
    "shrimp": "shellfish",
    "shrimps": "shellfish",
    "soy": "soy",
    "soya": "soy",
    "soybean": "soy",
    "soybeans": "soy",
    "nut": "tree_nut",
    "nuts": "tree_nut",
    "tree_nut": "tree_nut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "tree-nut": "tree_nut",
    "tree-nuts": "tree_nut",
    "treenut": "tree_nut",
    "treenuts": "tree_nut",
    "cashew": "tree_nut",
    "cashews": "tree_nut",
    "kaju": "tree_nut",
    "almond": "tree_nut",
    "almonds": "tree_nut",
    "badam": "tree_nut",
    "walnut": "tree_nut",
    "walnuts": "tree_nut",
    "akhrot": "tree_nut",
}

VEG_TYPE_ALIASES: dict[str, str] = {
    "veg": "veg",
    "vegetarian": "veg",
    "egg": "egg",
    "eggetarian": "egg",
    "nonveg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
    "non veg": "nonveg",
    "non vegetarian": "nonveg",
    "non-vegetarian": "nonveg",
}

OPEN_HOURS_RE = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")


def _clean_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_veg_type(value: Any) -> str:
    if not isinstance(value, str):
        return "unknown"
    return VEG_TYPE_ALIASES.get(_clean_token(value), "unknown")


def normalize_jain_friendly(value: Any, veg_type: str) -> bool | None:
    if veg_type in ("egg", "nonveg"):
        return False
    if veg_type == "unknown":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = _clean_token(value)
        if token == "true":
            return True
        if token == "false":
            return False
    return None


def normalize_dish_allergens(raw: Any) -> tuple[list[str], str]:
    """Return (sorted_canonical_allergens, allergen_status).

    Any missing, malformed, or unrecognized entry marks allergen_status as
    'unknown' so safety guardrails fail closed instead of treating it as safe.
    """
    if not isinstance(raw, list):
        return [], "unknown"

    canonical: set[str] = set()
    has_unknown = False
    for item in raw:
        if not isinstance(item, str):
            has_unknown = True
            continue
        token = _clean_token(item)
        if not token:
            has_unknown = True
            continue
        mapped = ALLERGEN_ALIASES.get(token)
        if mapped is None or mapped not in CANONICAL_ALLERGENS:
            has_unknown = True
            continue
        canonical.add(mapped)

    return sorted(canonical), ("unknown" if has_unknown else "known")


def normalize_user_allergens(raw: Any) -> list[str]:
    """Normalize known aliases while preserving unsupported allergens (e.g. 'fish')."""
    if not isinstance(raw, list):
        return []
    result: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        token = _clean_token(item)
        if not token:
            continue
        result.add(ALLERGEN_ALIASES.get(token, token))
    return sorted(result)


def parse_open_hours(value: Any) -> tuple[time | None, time | None]:
    if not isinstance(value, str):
        return None, None
    match = OPEN_HOURS_RE.fullmatch(value.strip())
    if not match:
        return None, None
    h1, m1, h2, m2 = (int(g) for g in match.groups())
    try:
        return time(h1, m1), time(h2, m2)
    except ValueError:
        return None, None


def to_decimal(value: Any, quantum: str) -> Decimal:
    """Convert JSON int/str/Decimal value exactly without binary float rounding."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got {type(value).__name__}")
    try:
        return Decimal(str(value)).quantize(Decimal(quantum))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric value: {value!r}") from exc


def get_database_url() -> str:
    load_dotenv(ENV_PATH, override=False)
    url = os.getenv("DATABASE_URL_UNPOOLED") or os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set in environment or twiggy_genie/.env"
        )
    return url


def load_json_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path.name}")
    return data


def prepare_restaurant_row(raw: dict[str, Any]) -> tuple[Any, ...]:
    open_hours = raw.get("open_hours")
    opens_at, closes_at = parse_open_hours(open_hours)
    is_open = raw["is_open"] if isinstance(raw.get("is_open"), bool) else False
    rating = raw.get("rating")
    price_band = raw.get("price_band")
    description = raw.get("description")
    return (
        str(raw["id"]).strip(),
        str(raw["name"]).strip(),
        str(raw["city"]).strip(),
        str(raw["cuisine"]).strip(),
        description if isinstance(description, str) else "",
        to_decimal(raw["lat"], "0.00001"),
        to_decimal(raw["lng"], "0.00001"),
        to_decimal(rating, "0.1") if rating is not None else None,
        open_hours.strip() if isinstance(open_hours, str) else None,
        opens_at,
        closes_at,
        is_open,
        int(price_band) if isinstance(price_band, int) and not isinstance(price_band, bool) else None,
    )


def prepare_dish_row(raw: dict[str, Any]) -> tuple[Any, ...]:
    veg_type = normalize_veg_type(raw.get("veg_type"))
    jain_friendly = normalize_jain_friendly(raw.get("jain_friendly"), veg_type)
    allergens, allergen_status = normalize_dish_allergens(raw.get("allergens"))
    spice_raw = raw.get("spice_level")
    spice_level = (
        spice_raw
        if isinstance(spice_raw, int) and not isinstance(spice_raw, bool)
        else None
    )
    rating_raw = raw.get("rating")
    return (
        str(raw["id"]).strip(),
        str(raw["restaurant_id"]).strip(),
        str(raw["name"]).strip(),
        veg_type,
        jain_friendly,
        spice_level,
        allergens,
        allergen_status,
        to_decimal(raw["price"], "0.01"),
        int(raw["prep_minutes"]),
        to_decimal(rating_raw, "0.1") if rating_raw is not None else None,
        True,
    )


UPSERT_RESTAURANT_SQL = """
INSERT INTO restaurants (
    id, name, city, cuisine, description, lat, lng, rating,
    open_hours, opens_at, closes_at, is_open, price_band
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s
)
ON CONFLICT (id) DO UPDATE SET
    name = EXCLUDED.name,
    city = EXCLUDED.city,
    cuisine = EXCLUDED.cuisine,
    description = EXCLUDED.description,
    lat = EXCLUDED.lat,
    lng = EXCLUDED.lng,
    rating = EXCLUDED.rating,
    open_hours = EXCLUDED.open_hours,
    opens_at = EXCLUDED.opens_at,
    closes_at = EXCLUDED.closes_at,
    is_open = EXCLUDED.is_open,
    price_band = EXCLUDED.price_band
"""

UPSERT_DISH_SQL = """
INSERT INTO dishes (
    id, restaurant_id, name, veg_type, jain_friendly, spice_level,
    allergens, allergen_status, price, prep_minutes, rating, is_available
) VALUES (
    %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s
)
ON CONFLICT (id) DO UPDATE SET
    restaurant_id = EXCLUDED.restaurant_id,
    name = EXCLUDED.name,
    veg_type = EXCLUDED.veg_type,
    jain_friendly = EXCLUDED.jain_friendly,
    spice_level = EXCLUDED.spice_level,
    allergens = EXCLUDED.allergens,
    allergen_status = EXCLUDED.allergen_status,
    price = EXCLUDED.price,
    prep_minutes = EXCLUDED.prep_minutes,
    rating = EXCLUDED.rating,
    is_available = EXCLUDED.is_available
"""


def seed(db_url: str | None = None) -> dict[str, Any]:
    url = db_url or get_database_url()
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    restaurants = [
        prepare_restaurant_row(r)
        for r in load_json_rows(DATA_DIR / "restaurants.json")
    ]
    dishes = [
        prepare_dish_row(d) for d in load_json_rows(DATA_DIR / "dishes.json")
    ]

    # prepare_threshold=None ensures safe operation even over PgBouncer transaction poolers.
    try:
        conn_ctx = psycopg.connect(url, prepare_threshold=None)
    except psycopg.OperationalError as exc:
        raise psycopg.OperationalError(str(exc)) from None

    with conn_ctx as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(schema_sql)
                cur.executemany(UPSERT_RESTAURANT_SQL, restaurants)
                cur.executemany(UPSERT_DISH_SQL, dishes)

                cur.execute("SELECT COUNT(*) FROM restaurants")
                restaurant_count = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM dishes")
                dish_count = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM restaurants WHERE is_open IS FALSE")
                closed_count = cur.fetchone()[0]
                cur.execute(
                    "SELECT COUNT(*) FROM restaurants WHERE closes_at < opens_at"
                )
                overnight_count = cur.fetchone()[0]
                cur.execute(
                    "SELECT veg_type, COUNT(*) FROM dishes GROUP BY veg_type ORDER BY veg_type"
                )
                veg_counts = dict(cur.fetchall())
                cur.execute(
                    "SELECT allergen_status, COUNT(*) FROM dishes GROUP BY allergen_status ORDER BY allergen_status"
                )
                allergen_status_counts = dict(cur.fetchall())

    return {
        "restaurants_upserted": len(restaurants),
        "dishes_upserted": len(dishes),
        "restaurants_total": restaurant_count,
        "dishes_total": dish_count,
        "closed_restaurants": closed_count,
        "overnight_restaurants": overnight_count,
        "veg_type_counts": veg_counts,
        "allergen_status_counts": allergen_status_counts,
    }


def main() -> None:
    stats = seed()
    print(
        f"Seeded successfully: "
        f"restaurants={stats['restaurants_total']} (upserted {stats['restaurants_upserted']}), "
        f"dishes={stats['dishes_total']} (upserted {stats['dishes_upserted']}), "
        f"closed={stats['closed_restaurants']}, "
        f"overnight={stats['overnight_restaurants']}, "
        f"veg_type={stats['veg_type_counts']}, "
        f"allergen_status={stats['allergen_status_counts']}"
    )


if __name__ == "__main__":
    main()
