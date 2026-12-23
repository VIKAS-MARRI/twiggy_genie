"""Unit tests for the self-contained Twiggy UI (index.html)."""

from __future__ import annotations

import re
from pathlib import Path

INDEX_PATH = Path(__file__).resolve().parent / "index.html"


def _read_html() -> str:
    return INDEX_PATH.read_text(encoding="utf-8")


def test_index_html_has_no_forbidden_apis() -> None:
    html = _read_html()
    for forbidden in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "new EventSource",
        "localStorage",
        "eval(",
    ):
        assert forbidden not in html, f"Forbidden API found in index.html: {forbidden}"
    assert "sessionStorage" in html
    assert "textContent" in html
    assert "Authorization" in html


def test_index_html_has_no_external_resources() -> None:
    html = _read_html()
    assert not re.search(r"(?:src|href)\s*=\s*['\"]https?://", html, re.I)
    assert not re.search(r"(?:src|href)\s*=\s*['\"]//", html, re.I)
    assert not re.search(r"@import\s+url\(", html, re.I)
    assert not re.search(r"url\(\s*['\"]?https?://", html, re.I)
    assert "<link" not in html.lower()
    assert not re.search(r"<script[^>]+src=", html, re.I)


def test_index_html_has_no_raw_bhai_copy() -> None:
    html = _read_html()
    assert not re.search(r"\bbhai\b", html, re.I)


def test_index_html_has_routes_food_menu_cart_checkout_genie_orders() -> None:
    html = _read_html()
    # Hash routes and preserved shell
    for marker in (
        'id="route-food"',
        'id="route-genie"',
        'id="route-orders"',
        'data-route="food"',
        'data-route="genie"',
        'data-route="orders"',
        'window.addEventListener("hashchange"',
        'class="mobile-bottom-nav"',
    ):
        assert marker in html, f"Missing route/shell marker: {marker}"

    # Cuisine chips
    for cuisine in (
        "South Indian",
        "Chinese",
        "Healthy",
        "North Indian",
        "Seafood",
        "Street Food",
        "Biryani",
        "Desserts",
    ):
        assert cuisine in html, f"Missing cuisine chip: {cuisine}"

    # Restaurant search & menu endpoints; never render restaurant description
    assert "/api/restaurants/search" in html
    assert "/api/restaurants/" in html
    assert "/menu" in html
    assert ".description" not in html
    assert '["description"]' not in html

    # Shared cart & checkout with explicit high-value ack and static COD label
    assert "/api/orders/preview" in html
    assert "acknowledge_total" in html
    assert "requires_acknowledgement" in html
    assert "Cash on delivery (demo)" in html
    assert "I approve exact total Rs " in html

    # Plain-language tool trace + Technical details toggle
    assert "Searched restaurants: " in html
    assert "Prepared order preview: Rs " in html
    assert "Technical details" in html

    # Voice & read-aloud rules
    assert "detectReplyLang" in html
    assert "rupees" in html
    assert "voiceQualityScore" in html
    assert "splitIntoSentences" in html
    assert "pendingConfirmation || state.pendingAckRequired" in html

    # 90s client timeout + Retry button + re-enable input
    assert "CHAT_CLIENT_TIMEOUT_MS = 90000" in html
    assert "new AbortController()" in html
    assert "signal: ctrl.signal" in html
    assert "retry-btn" in html
    assert 'el("chat-input").disabled = false' in html
    assert 'el("chat-send-btn").disabled = false' in html
    assert 'sendMessage("yes")' in html
    assert "Ek veg dosa" in html

    # Constraint chips & SSE event
    assert 'id="constraint-chips"' in html
    assert 'eventName === "constraints"' in html
    assert "/constraints/" in html

    # Orders tab & cancel
    assert "/api/orders" in html
    assert "/cancel" in html
    assert "ORDER_STEPS" in html
