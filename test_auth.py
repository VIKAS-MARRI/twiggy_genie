"""Phase 2 tests for auth, bearer-token resolution, profile API, and eval tokens."""

from __future__ import annotations

import secrets
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from auth import (
    CITY_CENTRES,
    AuthError,
    authenticate_bearer_token,
    hash_token,
)
from db import get_connection
from main import app

pytestmark = pytest.mark.integration

client = TestClient(app)


@pytest.fixture
def created_user_ids():
    """Track synthetic test user IDs and remove only those rows after each test."""
    ids: list[str] = []
    try:
        yield ids
    finally:
        if ids:
            with get_connection() as conn:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            "DELETE FROM users WHERE id = ANY(%s::uuid[])",
                            (ids,),
                        )


def _unique_email() -> str:
    return f"test-{uuid.uuid4().hex}@example.com"


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _signup_user(
    created_user_ids: list[str],
    *,
    email: str | None = None,
    password: str = "CorrectHorseBattery9!",
    city: str | None = "Bengaluru",
    diet: str | None = "veg",
    allergens: list[str] | None = None,
    budget: str | int | None = 500,
    address: str | None = "12 MG Road",
) -> tuple[str, dict, str]:
    addr_email = email or _unique_email()
    body = {"email": addr_email, "password": password}
    if city is not None:
        body["city"] = city
    if diet is not None:
        body["diet"] = diet
    if allergens is not None:
        body["allergens"] = allergens
    if budget is not None:
        body["default_budget"] = budget
    if address is not None:
        body["address"] = address

    resp = client.post("/api/auth/signup", json=body)
    assert resp.status_code == 201, resp.text
    data = resp.json()
    created_user_ids.append(data["user"]["id"])
    return addr_email, data, password


def test_signup_hashes_password_and_token_and_blocks_duplicate(
    created_user_ids: list[str],
) -> None:
    email, data, password = _signup_user(
        created_user_ids,
        allergens=["Peanuts", "fish"],
    )
    raw_token = data["token"]
    user_id = data["user"]["id"]

    assert data["token_type"] == "bearer"
    assert "password_hash" not in data["user"]
    assert data["user"]["email"] == email
    assert data["user"]["is_eval"] is False
    assert data["user"]["diet"] == "veg"
    assert data["user"]["allergens"] == ["fish", "peanut"]
    assert data["user"]["default_budget"] == "500.00"

    # Confirm DB stores Argon2id password hash and SHA-256 token hash only.
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT password_hash FROM users WHERE id = %s",
                (user_id,),
            )
            pw_hash = cur.fetchone()[0]
            assert pw_hash.startswith("$argon2id$")
            assert password not in pw_hash

            cur.execute(
                "SELECT token_hash FROM tokens WHERE user_id = %s",
                (user_id,),
            )
            stored_hashes = [row[0] for row in cur.fetchall()]
            assert stored_hashes == [hash_token(raw_token)]
            assert raw_token not in stored_hashes

    # Duplicate email (different casing) returns 409.
    dup = client.post(
        "/api/auth/signup",
        json={"email": email.upper(), "password": password},
    )
    assert dup.status_code == 409


def test_login_success_and_wrong_password(created_user_ids: list[str]) -> None:
    email, signup_data, password = _signup_user(created_user_ids)

    ok = client.post(
        "/api/auth/login",
        json={"email": email.upper(), "password": password},
    )
    assert ok.status_code == 200
    login_data = ok.json()
    assert login_data["user"]["id"] == signup_data["user"]["id"]
    assert login_data["token"] != signup_data["token"]
    assert "password_hash" not in login_data["user"]

    wrong_pw_value = "DefinitelyWrongPassword!"
    wrong = client.post(
        "/api/auth/login",
        json={"email": email, "password": wrong_pw_value},
    )
    assert wrong.status_code == 401
    assert wrong_pw_value not in wrong.text

    unknown = client.post(
        "/api/auth/login",
        json={"email": _unique_email(), "password": wrong_pw_value},
    )
    assert unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_bad_missing_expired_and_revoked_tokens(
    created_user_ids: list[str],
) -> None:
    # Missing header
    assert client.get("/api/profile").status_code == 401
    # Non-bearer scheme
    assert (
        client.get("/api/profile", headers={"Authorization": "Basic abc"}).status_code
        == 401
    )
    # Random unknown token
    fake_token = secrets.token_urlsafe(32)
    assert client.get("/api/profile", headers=_auth_header(fake_token)).status_code == 401
    with pytest.raises(AuthError):
        authenticate_bearer_token(fake_token)
    with pytest.raises(AuthError):
        authenticate_bearer_token(None)
    with pytest.raises(AuthError):
        authenticate_bearer_token("   ")

    # Real token works via shared resolver (MCP reuse)
    _, data, _ = _signup_user(created_user_ids)
    token = data["token"]
    resolved = authenticate_bearer_token(token)
    assert str(resolved.id) == data["user"]["id"]

    # Expired token rejected
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE tokens SET expires_at = %s WHERE token_hash = %s",
                    (datetime.now(timezone.utc) - timedelta(seconds=5), hash_token(token)),
                )
    assert client.get("/api/profile", headers=_auth_header(token)).status_code == 401
    with pytest.raises(AuthError):
        authenticate_bearer_token(token)

    # Revoked non-expired token rejected
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE tokens
                    SET expires_at = %s, revoked_at = now()
                    WHERE token_hash = %s
                    """,
                    (datetime.now(timezone.utc) + timedelta(hours=1), hash_token(token)),
                )
    assert client.get("/api/profile", headers=_auth_header(token)).status_code == 401
    with pytest.raises(AuthError):
        authenticate_bearer_token(token)


def test_invalid_inputs_rejected_without_echoing_password(
    created_user_ids: list[str],
) -> None:
    short_pw = "tiny12"
    resp = client.post(
        "/api/auth/signup",
        json={"email": _unique_email(), "password": short_pw},
    )
    assert resp.status_code == 422
    assert short_pw not in resp.text

    _, data, _ = _signup_user(created_user_ids)
    headers = _auth_header(data["token"])

    # Invalid diet, city, budget, allergens, empty patch, partial coords
    bad_eval_payloads = [
        {"diet": "vegan", "allergens": [], "city": "Hyderabad", "budget": 500},
        {"diet": "unknown", "allergens": [], "city": "Hyderabad", "budget": 500},
        {"diet": "veg", "allergens": [], "city": "Kolkata", "budget": 500},
        {"diet": "veg", "allergens": [], "city": "Hyderabad", "budget": 0},
        {"diet": "veg", "allergens": [], "city": "Hyderabad", "budget": -50},
        {"diet": "veg", "allergens": [], "city": "Hyderabad", "budget": 100.123},
        {"diet": "veg", "allergens": [], "city": "Hyderabad", "budget": True},
        {"diet": "veg", "allergens": [""], "city": "Hyderabad", "budget": 500},
    ]
    for payload in bad_eval_payloads:
        r = client.post("/api/eval/token", json=payload)
        assert r.status_code == 422, f"Expected 422 for {payload}, got {r.status_code}"

    bad_profile_payloads = [
        {},
        {"diet": "unknown"},
        {"diet": "keto"},
        {"city": "Jaipur"},
        {"default_budget": 0},
        {"default_budget": -1},
        {"default_budget": "12.345"},
        {"delivery_lat": 12.9},
        {"delivery_lat": 95, "delivery_lng": 77.5},
        {"delivery_lat": "not-a-number", "delivery_lng": 77.5},
        {"allergens": ["  "]},
    ]
    for payload in bad_profile_payloads:
        r = client.patch("/api/profile", json=payload, headers=headers)
        assert r.status_code == 422, f"Expected 422 for {payload}, got {r.status_code}"


def test_eval_token_contract_fresh_users_city_centre_and_unsupported_allergen(
    created_user_ids: list[str],
) -> None:
    payload = {
        "diet": "veg",
        "allergens": ["peanuts", "fish"],
        "city": "hyderabad",
        "budget": 500,
    }
    r1 = client.post("/api/eval/token", json=payload)
    r2 = client.post("/api/eval/token", json=payload)
    assert r1.status_code == 200
    assert r2.status_code == 200

    b1, b2 = r1.json(), r2.json()
    assert list(b1.keys()) == ["token"]
    assert list(b2.keys()) == ["token"]
    assert isinstance(b1["token"], str) and len(b1["token"]) >= 32
    assert b1["token"] != b2["token"]

    p1 = client.get("/api/profile", headers=_auth_header(b1["token"])).json()
    p2 = client.get("/api/profile", headers=_auth_header(b2["token"])).json()
    created_user_ids.extend([p1["id"], p2["id"]])

    assert p1["id"] != p2["id"]
    assert p1["is_eval"] is True
    assert p2["is_eval"] is True
    assert p1["diet"] == "veg"
    assert p1["allergens"] == ["fish", "peanut"]
    assert p1["city"] == "Hyderabad"
    assert p1["default_budget"] == "500.00"

    expected_lat, expected_lng, expected_addr = CITY_CENTRES["Hyderabad"]
    assert Decimal(p1["delivery_lat"]) == expected_lat
    assert Decimal(p1["delivery_lng"]) == expected_lng
    assert p1["delivery_address"] == expected_addr

    # Confirm only the token hash is stored in DB.
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT token_hash FROM tokens WHERE user_id = %s",
                (p1["id"],),
            )
            hashes = [row[0] for row in cur.fetchall()]
    assert hashes == [hash_token(b1["token"])]
    assert b1["token"] not in hashes


def test_user_cannot_read_or_modify_another_users_profile(
    created_user_ids: list[str],
) -> None:
    _, user_a_data, _ = _signup_user(
        created_user_ids, city="Bengaluru", diet="veg", allergens=["peanut"], budget=300
    )
    _, user_b_data, _ = _signup_user(
        created_user_ids, city="Mumbai", diet="jain", allergens=["dairy"], budget=700
    )
    id_a = user_a_data["user"]["id"]
    id_b = user_b_data["user"]["id"]
    headers_a = _auth_header(user_a_data["token"])
    headers_b = _auth_header(user_b_data["token"])

    # Query param user_id is ignored — always returns authenticated user A.
    r_get = client.get(f"/api/profile?user_id={id_b}", headers=headers_a)
    assert r_get.status_code == 200
    assert r_get.json()["id"] == id_a

    # Smuggling user_id / id / is_eval / email in PATCH body is rejected (422).
    for forbidden in (
        {"user_id": id_b, "city": "Delhi"},
        {"id": id_b, "city": "Delhi"},
        {"is_eval": True},
        {"email": _unique_email()},
    ):
        r_forb = client.patch("/api/profile", json=forbidden, headers=headers_a)
        assert r_forb.status_code == 422

    # Query param user_id on PATCH still updates ONLY user A.
    r_patch = client.patch(
        f"/api/profile?user_id={id_b}",
        json={
            "city": "Delhi",
            "diet": "eggetarian",
            "allergens": ["soy", "sesame"],
            "address": "42 Connaught Place",
            "default_budget": "450.50",
        },
        headers=headers_a,
    )
    assert r_patch.status_code == 200
    updated_a = r_patch.json()
    assert updated_a["id"] == id_a
    assert updated_a["city"] == "Delhi"
    assert updated_a["diet"] == "eggetarian"
    assert updated_a["allergens"] == ["sesame", "soy"]
    assert updated_a["delivery_address"] == "42 Connaught Place"
    assert updated_a["default_budget"] == "450.50"
    delhi_lat, delhi_lng, _ = CITY_CENTRES["Delhi"]
    assert Decimal(updated_a["delivery_lat"]) == delhi_lat
    assert Decimal(updated_a["delivery_lng"]) == delhi_lng

    # Verify user B is completely unchanged.
    still_b = client.get("/api/profile", headers=headers_b).json()
    assert still_b["id"] == id_b
    assert still_b["city"] == "Mumbai"
    assert still_b["diet"] == "jain"
    assert still_b["allergens"] == ["dairy"]
    assert still_b["default_budget"] == "700.00"


def test_logout_revokes_token_immediately(created_user_ids: list[str]) -> None:
    _, data, _ = _signup_user(created_user_ids)
    headers = _auth_header(data["token"])

    assert client.get("/api/profile", headers=headers).status_code == 200
    r_out = client.post("/api/auth/logout", headers=headers)
    assert r_out.status_code == 200
    assert r_out.json() == {"status": "logged_out"}

    # Revoked token must now return 401 everywhere.
    assert client.get("/api/profile", headers=headers).status_code == 401
    assert client.post("/api/auth/logout", headers=headers).status_code == 401


def test_eval_token_rate_limit(monkeypatch, created_user_ids: list[str]) -> None:
    import main

    monkeypatch.setenv("EVAL_TOKEN_RATE_LIMIT_PER_MIN", "2")
    main._reset_eval_rate_limiter()
    try:
        payload = {"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 500}
        r1 = client.post("/api/eval/token", json=payload)
        assert r1.status_code == 200
        created_user_ids.append(
            client.get("/api/profile", headers=_auth_header(r1.json()["token"])).json()["id"]
        )
        r2 = client.post("/api/eval/token", json=payload)
        assert r2.status_code == 200
        created_user_ids.append(
            client.get("/api/profile", headers=_auth_header(r2.json()["token"])).json()["id"]
        )
        r3 = client.post("/api/eval/token", json=payload)
        assert r3.status_code == 429
        assert "retry-after" in {k.lower() for k in r3.headers}
    finally:
        main._reset_eval_rate_limiter()


def test_fix8_rate_limit_ignores_spoofed_leftmost_x_forwarded_for(monkeypatch) -> None:
    from types import SimpleNamespace
    import main

    monkeypatch.setenv("EVAL_TOKEN_RATE_LIMIT_PER_MIN", "2")
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.delenv("TRUSTED_PROXY_COUNT", raising=False)
    main._reset_eval_rate_limiter()

    def _fake_req(headers: dict[str, str], host: str = "10.0.0.1"):
        return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host))

    try:
        # Attacker spoofs different leftmost X-Forwarded-For values; proxy appends real IP rightmost.
        ip1 = main._extract_client_ip(_fake_req({"x-forwarded-for": "1.1.1.1, 203.0.113.42"}))
        ip2 = main._extract_client_ip(_fake_req({"x-forwarded-for": "9.9.9.9, 203.0.113.42"}))
        assert ip1 == "203.0.113.42"
        assert ip2 == "203.0.113.42"

        # Rate limiter must share one bucket and return 429 on 3rd attempt despite spoofed prefix.
        main._check_eval_token_rate_limit(ip1)
        main._check_eval_token_rate_limit(ip2)
        with pytest.raises(Exception) as exc_info:
            main._check_eval_token_rate_limit(
                main._extract_client_ip(_fake_req({"x-forwarded-for": "8.8.8.8, 203.0.113.42"}))
            )
        assert getattr(exc_info.value, "status_code", None) == 429

        # On Render (RENDER=true), prefer True-Client-IP / CF-Connecting-IP set by Render's Cloudflare edge.
        monkeypatch.setenv("RENDER", "true")
        assert (
            main._extract_client_ip(
                _fake_req(
                    {
                        "x-forwarded-for": "1.1.1.1, 10.0.0.2",
                        "true-client-ip": "198.51.100.7",
                    }
                )
            )
            == "198.51.100.7"
        )
        assert (
            main._extract_client_ip(
                _fake_req(
                    {
                        "x-forwarded-for": "1.1.1.1, 10.0.0.2",
                        "cf-connecting-ip": "198.51.100.8",
                    }
                )
            )
            == "198.51.100.8"
        )
    finally:
        main._reset_eval_rate_limiter()
