"""Stateless NLU, confirmation-phrase, grounding, and safety helpers for Twiggy Genie.

Extracted from genie.py for modularity and testability. All functions here are
deterministic and side-effect-free (except the read-only catalog dish-name cache
populated from Postgres on first lookup).
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from db import get_connection
from guardrails import (
    PERSISTABLE_ALLERGENS,
    UNTRACKED_ALLERGENS,
    merge_effective_allergens,
    tighten_max_decimal,
    tighten_max_int,
)

# Strict whole-message confirmation phrases (English + Hinglish).
# Casual/ambiguous acknowledgments ("ok", "okay", "sure", "ha", "y") are excluded.
_CLEAR_YES_PHRASES = frozenset(
    {
        "yes",
        "yep",
        "yup",
        "yeah",
        "yes please",
        "yes confirm",
        "yes confirm order",
        "yes confirm the order",
        "yes go ahead",
        "yes place it",
        "yes place order",
        "yes place the order",
        "confirm",
        "confirmed",
        "confirm order",
        "confirm the order",
        "place it",
        "place order",
        "place the order",
        "go ahead",
        "go ahead and order",
        "go ahead and place the order",
        "haan",
        "han",
        "haanji",
        "haan ji",
        "hanji",
        "han ji",
        "haan order kar do",
        "haan order kardo",
        "kar do",
        "kardo",
        "order kar do",
        "order kardo",
        "confirm kar do",
        "confirm kardo",
        "theek hai kar do",
        "thik hai kar do",
        "pakka",
        "bilkul",
        "chalo kar do",
    }
)

_CLEAR_NO_PHRASES = frozenset(
    {
        "no",
        "n",
        "nope",
        "nah",
        "no thanks",
        "no thank you",
        "cancel",
        "cancel it",
        "stop",
        "dont",
        "don't",
        "do not order",
        "dont order",
        "don't order",
        "never mind",
        "nevermind",
        "abort",
        "nahi",
        "na",
        "nahin",
        "mat karo",
        "cancel kar do",
        "cancel kardo",
        "nahi cancel kar do",
        "nahi cancel kardo",
        "nahin cancel kar do",
        "rehne do",
        "rhne do",
        "abhi nahi",
    }
)

_NEGATION_OR_HEDGE_WORDS = re.compile(
    r"\b(no|not|but|maybe|perhaps|wait|change|swap|instead|except|if|unless|however|actually|less|more|nahi|mat)\b",
    re.I,
)

# Clear Hindi/Hinglish lexical markers (avoids English collisions like "do", "me", "hi").
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_WORD_RE = re.compile(
    r"\b(kuch|khana|khaana|bhai|yaar|karo|kardo|batao|bataiye|accha|achha|chahiye|"
    r"nahi|nahin|haan|haanji|hanji|mujhe|mera|meri|mere|bina|andar|thoda|thodi|"
    r"teekha|teekhi|meetha|mitha|sirf|dikhao|dedo|bhejo|pakka|bilkul|rehne|dijiye|"
    r"wala|wali|hain|hai|ek|moongfali|anda)\b",
    re.I,
)
_HINGLISH_PHRASE_RE = re.compile(
    r"\b(kar\s+do|ke\s+andar|se\s+allergy|mat\s+karo|theek\s+hai|thik\s+hai|chalo\s+kar|order\s+kar|haan\s+ji)\b",
    re.I,
)

# Deterministic chat-stated allergen/diet extractors (defense-in-depth in Python code).
_ALLERGEN_TERM_MAP: dict[str, str] = {
    "peanut": "peanut",
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "moongfali": "peanut",
    "mungfali": "peanut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "treenut": "tree_nut",
    "treenuts": "tree_nut",
    "nut": "tree_nut",
    "nuts": "tree_nut",
    "cashew": "tree_nut",
    "cashews": "tree_nut",
    "kaju": "tree_nut",
    "almond": "tree_nut",
    "almonds": "tree_nut",
    "badam": "tree_nut",
    "walnut": "tree_nut",
    "walnuts": "tree_nut",
    "akhrot": "tree_nut",
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "doodh": "dairy",
    "egg": "egg",
    "eggs": "egg",
    "anda": "egg",
    "ande": "egg",
    "gluten": "gluten",
    "wheat": "gluten",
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
    "fish": "fish",
    "machli": "fish",
    "sesame": "sesame",
    "til": "sesame",
    "mustard": "mustard",
    "sarson": "mustard",
}
_ALLERGEN_ALT = "|".join(
    sorted((re.escape(k) for k in _ALLERGEN_TERM_MAP), key=len, reverse=True)
)
_NON_ALLERGEN_WORDS = frozenset(
    {
        "a", "an", "the", "any", "some", "my", "me", "i", "it", "is", "are", "was",
        "no", "not", "without", "bina", "avoid", "skip", "exclude", "free", "ke",
        "ka", "ki", "se", "hai", "hain", "ho", "aur", "ya", "and", "or", "please",
        "pls", "plz", "thanks", "thank", "today", "tonight", "now", "here", "for",
        "in", "on", "to", "of", "from", "with", "that", "this", "dish", "dishes",
        "food", "meal", "item", "items", "order", "option", "options", "problem",
        "worries", "worry", "idea", "rush", "hurry", "doubt", "change", "more",
        "less", "extra", "spicy", "mild", "hot", "cold", "sweet", "veg", "jain",
        "nonveg", "vegetarian", "eggetarian", "butter", "oil", "sauce", "powder",
        "allergy", "allergic", "intolerance", "intolerant", "sick", "ill", "mat",
        "daalna", "dalna", "dalo", "daalo", "nahi", "khaa", "kha", "sakta", "sakti",
        "khata", "khati", "also", "too", "really", "very", "just", "only", "make",
        "makes", "give", "gives", "under", "below", "max", "within", "min", "mins",
        "minute", "minutes", "rs", "inr",
    }
)
_NEGATED_ALLERGY_CLAUSE_RE = re.compile(
    r"\b(?:i(?:'m|\s+am)?\s+)?(?:not|never|no\s+longer)\s+(?:allergic|intolerant)\s+to\s+[^.;!?\n]+|"
    r"\b(?:i\s+)?(?:don'?t|do\s+not|never)\s+have\s+(?:a|an|any)?\s*[a-z][a-z\s-]{0,40}?\s*(?:allergy|intolerance)\b",
    re.I,
)
# Explicit allergy/intolerance phrasing: unknown words are preserved so guardrails fail closed.
_EXPLICIT_LIST_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "allergic to X, Y and Z" / "allergy to X and Y" / "intolerant to X"
    re.compile(
        r"\b(?:allergic|allergy|intolerant)\s+to\s+(?:any\s+)?([a-z][a-z\s,-]{0,80}?)(?=[.;!?\n]|(?:\s+\b(?:but|so|please|for|under|within|in\s+\d|i\s+want|i\s+need|show|order|get)\b)|$)",
        re.I,
    ),
    # "I can't eat X, Y or Z" / "cannot have X"
    re.compile(
        r"\b(?:can'?t|cant|cannot)\s+(?:eat|have|take|consume|tolerate)\s+(?:any\s+)?([a-z][a-z\s,-]{0,80}?)(?=[.;!?\n]|(?:\s+\b(?:but|so|because|please|for|under|within|in\s+\d)\b)|$)",
        re.I,
    ),
    # "X, Y make(s) me sick"
    re.compile(
        r"(?:^|[.;!?\n]\s*)([a-z][a-z\s,-]{0,60}?)\s+makes?\s+me\s+(?:sick|ill|nauseous|vomit)\b",
        re.I,
    ),
)
# Casual exclusion phrasing: accept ONLY tracked allergens + UNTRACKED_ALLERGENS
# so ordinary requests ("no onion", "sugar free", "without ice", "skip the drinks")
# never lock out every dish on the menu.
_CASUAL_LIST_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "no X, Y or Z" / "without X, Y and Z" / "avoid X" / "skip X" / "exclude X" / "bina X aur Y"
    re.compile(
        r"\b(?:no|without|bina|avoid|skip|exclude)\s+(?:any\s+)?([a-z][a-z\s,-]{0,80}?)(?=[.;!?\n]|(?:\s+\b(?:but|so|please|allergy|allergic|ke\b|under|within|in\s+\d|veg\b|jain\b|dessert|dosa|biryani|curry|meal|options|food|dish)\b)|$)",
        re.I,
    ),
    # Hinglish: "moongfali mat daalna" / "kaju, badam mat dalna"
    re.compile(
        r"(?:^|[.;,!?\n]\s*)([a-z][a-z\s,-]{0,60}?)\s+mat\s+daa?l(?:na|o|iye)\b",
        re.I,
    ),
    # Hinglish: "anda nahi khaa sakta" / "moongfali nahi khata"
    re.compile(
        r"(?:^|[.;,!?\n]\s*)([a-z][a-z\s,-]{0,60}?)\s+nahi\s+(?:khaa?|khata|khati)\b",
        re.I,
    ),
)
_EXPLICIT_SINGLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "peanut allergy", "soy se allergy", "lactose intolerance"
    re.compile(rf"\b({_ALLERGEN_ALT})\s+(?:se\s+)?(?:allergy|allergic|intolerance|intolerant)\b", re.I),
    # Unknown single-word allergy: "kiwi allergy", "mustard se allergy"
    re.compile(r"\b([a-z]{3,24})\s+(?:se\s+)?(?:allergy|intolerance)\b", re.I),
)
_CASUAL_SINGLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "nut-free", "gluten free", "dairy-free", "tree nut free", "fish-free"
    re.compile(rf"\b({_ALLERGEN_ALT})[\s-]+free\b", re.I),
    # Direct known/untracked allergen in short "no <allergen>" even when followed by dish word ("no peanut butter")
    re.compile(rf"\b(?:no|without|bina|avoid|skip|exclude)\s+(?:any\s+)?({_ALLERGEN_ALT})\b", re.I),
)
_LIST_CLAUSE_PATTERNS = _EXPLICIT_LIST_CLAUSE_PATTERNS + _CASUAL_LIST_CLAUSE_PATTERNS
_SINGLE_ALLERGEN_PATTERNS = _EXPLICIT_SINGLE_PATTERNS + _CASUAL_SINGLE_PATTERNS
_NEGATED_ALLERGY_PREFIX_RE = re.compile(r"\b(?:not|never|no\s+longer)\s*$", re.I)

# Deterministic price (max_total) and delivery ETA (max_eta) extractors.
_ETA_LIMIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:within|in|under|below|max(?:imum)?|at\s+most|less\s+than)\s+(\d{1,3})\s*(?:mins?|minutes?)\b",
        re.I,
    ),
    re.compile(
        r"\b(\d{1,3})\s*(?:mins?|minutes?)\s+ke\s+(?:andar|ander|bheetar)\b",
        re.I,
    ),
)
_NON_PRICE_UNIT_AFTER_RE = re.compile(
    r"^\s*(?:kms?|kilomet(?:er|re)s?|items?|people|persons?|guests?|pax|mins?|minutes?)\b",
    re.I,
)
_PRICE_LIMIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:under|below|max(?:imum)?|at\s+most|less\s+than|with\s*in|budget(?:\s+of)?)\s*(₹|rs\.?|inr)?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?\b",
        re.I,
    ),
    re.compile(
        r"(₹|rs\.?|inr)\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?\s+ke\s+(?:andar|ander|niche|neeche|under)\b",
        re.I,
    ),
    re.compile(
        r"()\b(\d{2,6})(?:\.(\d{1,2}))?\s+ke\s+(?:andar|ander|niche|neeche)\b",
        re.I,
    ),
)


def _split_allergen_candidates(raw_clause: str, *, allow_unknown: bool = True) -> list[str]:
    parts = re.split(r"\s*(?:,|/|\band\b|\bor\b|\baur\b|\bya\b)\s*", raw_clause.strip().lower())
    out: list[str] = []
    for part in parts:
        cleaned = re.sub(r"[^a-z\s-]", " ", part).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            continue
        # Remove leading/trailing filler words (e.g. "no", "any", "butter", "please")
        if cleaned in _ALLERGEN_TERM_MAP:
            out.append(_ALLERGEN_TERM_MAP[cleaned])
            continue
        words = [w for w in cleaned.split() if w not in _NON_ALLERGEN_WORDS]
        if not words:
            continue
        joined = " ".join(words)
        if joined in _ALLERGEN_TERM_MAP:
            out.append(_ALLERGEN_TERM_MAP[joined])
            continue
        # Check for known multi-word terms like "tree nut" inside longer phrases
        matched_known = False
        for term, canonical in sorted(_ALLERGEN_TERM_MAP.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{re.escape(term)}\b", joined):
                if canonical not in out:
                    out.append(canonical)
                matched_known = True
        if not matched_known and allow_unknown:
            # Preserve unknown allergen word ONLY from explicit allergy/intolerance phrasing.
            token = words[0].strip("-")
            if len(token) >= 3 and token not in _NON_ALLERGEN_WORDS and token not in out:
                out.append(token)
    return out


def extract_chat_limits(user_message: str) -> tuple[Decimal | None, int | None]:
    """Deterministically extract max_total (rupees) and max_eta (minutes) from chat text."""
    if not user_message or not isinstance(user_message, str):
        return None, None

    text = user_message.strip()
    max_eta: int | None = None
    masked = text
    for pat in _ETA_LIMIT_PATTERNS:
        for match in pat.finditer(masked):
            try:
                mins = int(match.group(1))
            except ValueError:
                continue
            if 1 <= mins <= 600:
                max_eta = tighten_max_int(max_eta, mins)
        masked = pat.sub(" ", masked)

    max_total: Decimal | None = None
    for pat in _PRICE_LIMIT_PATTERNS:
        for match in pat.finditer(masked):
            has_currency = bool(match.group(1))
            whole = match.group(2).replace(",", "")
            frac = match.group(3)
            trailing = masked[match.end() : match.end() + 20]
            if _NON_PRICE_UNIT_AFTER_RE.match(trailing):
                continue
            raw_num = f"{whole}.{frac}" if frac else whole
            try:
                dec = Decimal(raw_num).quantize(Decimal("0.01"))
            except Exception:
                continue
            if dec <= 0:
                continue
            if not has_currency and dec < Decimal("20"):
                continue
            max_total = tighten_max_decimal(max_total, dec)

    return max_total, max_eta


def is_hinglish_message(text: str) -> bool:
    """Return True only when user text clearly contains Devanagari or Hindi/Hinglish terms."""
    if not text or not isinstance(text, str):
        return False
    if _DEVANAGARI_RE.search(text):
        return True
    if _HINGLISH_PHRASE_RE.search(text):
        return True
    return bool(_HINGLISH_WORD_RE.search(text))


_URDU_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_CASUAL_BHAI_RE = re.compile(r"\s*,?\s*\bbhai\b\s*,?\s*", re.I)


def sanitize_bot_tone(text: str) -> str:
    """Keep bot replies neutral and friendly by removing casual 'bhai'."""
    if not text or not isinstance(text, str):
        return text
    cleaned = _CASUAL_BHAI_RE.sub(" ", text)
    cleaned = re.sub(r"\s+([.!?,;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def is_wrong_script_reply(user_message: str, reply_text: str) -> bool:
    """Return True when reply script/language mismatches the user's latest message.

    Never allows Devanagari or Urdu/Arabic script unless the user typed it, and
    never allows Hinglish replies to English messages.
    """
    if not user_message or not reply_text:
        return False
    if not _DEVANAGARI_RE.search(user_message) and _DEVANAGARI_RE.search(reply_text):
        return True
    if not _URDU_ARABIC_RE.search(user_message) and _URDU_ARABIC_RE.search(reply_text):
        return True
    if not is_hinglish_message(user_message) and is_hinglish_message(reply_text):
        return True
    return False


_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dessert", re.compile(r"\b(?:desserts?|sweets?|mithai|meetha|mitha|ice\s+cream)\b", re.I)),
    ("biryani", re.compile(r"\bbiryanis?\b", re.I)),
    ("south indian", re.compile(r"\bsouth\s+indian\b", re.I)),
    ("north indian", re.compile(r"\bnorth\s+indian\b", re.I)),
    ("chinese", re.compile(r"\b(?:indo[-\s]?)?chinese\b", re.I)),
    ("street food", re.compile(r"\b(?:street\s+food|chaat)\b", re.I)),
    ("healthy", re.compile(r"\b(?:healthy|salads?)\b", re.I)),
    ("seafood", re.compile(r"\b(?:seafood|sea\s+food)\b", re.I)),
    ("dosa", re.compile(r"\bdosas?\b", re.I)),
    ("idli", re.compile(r"\bidlis?\b", re.I)),
    ("paneer", re.compile(r"\bpaneer\b", re.I)),
    ("curry", re.compile(r"\bcurr(?:y|ies)\b", re.I)),
    ("fried rice", re.compile(r"\bfried\s+rice\b", re.I)),
)
_CATEGORY_TO_CUISINE: dict[str, str] = {
    "dessert": "Desserts",
    "biryani": "Biryani",
    "south indian": "South Indian",
    "north indian": "North Indian",
    "chinese": "Chinese",
    "street food": "Street Food",
    "healthy": "Healthy",
    "seafood": "Seafood",
}


def category_to_cuisine(category: str | None) -> str | None:
    """Map an extracted category to canonical restaurants.cuisine value."""
    if not category:
        return None
    return _CATEGORY_TO_CUISINE.get(category.strip().lower())
_NEW_REQUEST_MARKER_RE = re.compile(
    r"\b(?:forget|instead|switch\s+to|new\s+order|start\s+over|different\s+order|never\s*mind|actually\s+i\s+want)\b",
    re.I,
)


def extract_chat_category(user_message: str) -> str | None:
    """Extract an explicit dish/category stated in chat (never infer unstated categories)."""
    if not user_message or not isinstance(user_message, str):
        return None
    for label, pat in _CATEGORY_PATTERNS:
        if pat.search(user_message):
            return label
    return None


def is_unrelated_new_request(user_message: str, current_category: str | None) -> bool:
    """Return True when the user clearly starts a new request for a different category."""
    if not current_category or not user_message:
        return False
    new_cat = extract_chat_category(user_message)
    if new_cat and new_cat != current_category and _NEW_REQUEST_MARKER_RE.search(user_message):
        return True
    if _NEW_REQUEST_MARKER_RE.search(user_message) and re.search(r"\b(?:forget|start\s+over|new\s+order)\b", user_message, re.I):
        return True
    return False


_ALLERGEN_CHIP_LABELS: dict[str, str] = {
    "dairy": "Dairy-free",
    "peanut": "Peanut-free",
    "tree_nut": "Tree nut-free",
    "gluten": "Gluten-free",
    "egg": "Egg-free",
    "shellfish": "Shellfish-free",
    "soy": "Soy-free",
}
_DIET_CHIP_LABELS: dict[str, str] = {
    "veg": "Veg",
    "jain": "Jain",
    "eggetarian": "Eggetarian",
    "nonveg": "Non-veg",
}


def _fmt_rupees_short(val: Decimal) -> str:
    q = Decimal(str(val)).quantize(Decimal("0.01"))
    if q == q.to_integral_value():
        return str(int(q))
    return str(q)


def format_constraint_chips(
    *,
    max_total: Decimal | None = None,
    max_eta: int | None = None,
    session_allergens: list[str] | None = None,
    session_diet: str | None = None,
    category: str | None = None,
) -> list[dict[str, str]]:
    """Build compact UI chip descriptors from active user-stated conversation constraints."""
    chips: list[dict[str, str]] = []
    if max_total is not None:
        chips.append({"key": "max_total", "label": f"Up to Rs {_fmt_rupees_short(max_total)}"})
    if max_eta is not None:
        chips.append({"key": "max_eta", "label": f"Within {int(max_eta)} min"})
    for alg in (session_allergens or []):
        label = _ALLERGEN_CHIP_LABELS.get(alg, f"{alg.replace('_', ' ').title()}-free")
        chips.append({"key": f"allergen:{alg}", "label": label})
    if session_diet:
        d_low = session_diet.strip().lower()
        chips.append({"key": "diet", "label": _DIET_CHIP_LABELS.get(d_low, d_low.title())})
    if category:
        chips.append({"key": "category", "label": category.strip().title()})
    return chips


def build_active_constraints_block(
    *,
    max_total: Decimal | None = None,
    max_eta: int | None = None,
    session_allergens: list[str] | None = None,
    session_diet: str | None = None,
    category: str | None = None,
) -> str:
    """Format active user-stated constraints as labelled data for every LLM turn."""
    items: list[str] = []
    if max_total is not None:
        items.append(f"- max_total: Rs {_fmt_rupees_short(max_total)}")
    if max_eta is not None:
        items.append(f"- max_eta: {int(max_eta)} min")
    if session_allergens:
        items.append(f"- extra_allergens: {', '.join(session_allergens)}")
    if session_diet:
        items.append(f"- diet_note: {session_diet}")
    if category:
        items.append(f"- category: {category}")
    header = (
        "Active conversation constraints (structured user-stated data — apply strictly; "
        "do NOT infer or invent limits the user did not state):"
    )
    if not items:
        return f"{header}\n- none (only saved profile applies; do not invent budget, ETA, or diet limits)."
    return header + "\n" + "\n".join(items)


def clear_constraint_field(state: dict[str, Any], chip_key: str) -> dict[str, Any]:
    """Return a copy of conversation constraint state with one chip key cleared."""
    updated = dict(state)
    key = chip_key.strip().lower()
    if key == "max_total":
        updated["session_max_total"] = None
    elif key == "max_eta":
        updated["session_max_eta"] = None
    elif key == "diet":
        updated["session_diet"] = None
    elif key == "category":
        updated["session_category"] = None
    elif key.startswith("allergen:"):
        target = key.split(":", 1)[1].strip()
        existing = list(updated.get("session_allergens") or [])
        updated["session_allergens"] = [a for a in existing if str(a).strip().lower() != target]
    return updated


_ORDINAL_MAP: dict[str, int] = {
    "first": 1, "1st": 1, "one": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
}
_ORDINAL_REF_RE = re.compile(
    r"\b(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|1st|2nd|3rd|4th|5th|6th|7th|8th)\s*(?:one|item|dish|option)?\b",
    re.I,
)


def extract_shown_items(tool_name: str, result: Any, *, limit: int = 8) -> list[dict[str, Any]]:
    """Extract compact numbered list of shown dishes from search_restaurants or get_menu."""
    if not isinstance(result, dict):
        return []
    out: list[dict[str, Any]] = []
    if tool_name == "search_restaurants":
        for rest in result.get("restaurants") or []:
            if not isinstance(rest, dict):
                continue
            rid = rest.get("id")
            rname = rest.get("name")
            for d in rest.get("matching_dishes") or []:
                if not isinstance(d, dict) or not d.get("id"):
                    continue
                out.append(
                    {
                        "index": len(out) + 1,
                        "id": str(d.get("id")),
                        "name": str(d.get("name") or ""),
                        "restaurant_id": str(rid or ""),
                        "restaurant_name": str(rname or ""),
                        "price": str(d.get("price") or ""),
                        "veg_type": str(d.get("veg_type") or ""),
                        "jain_friendly": d.get("jain_friendly"),
                        "spice_level": d.get("spice_level"),
                        "allergens": list(d.get("allergens") or []),
                    }
                )
                if len(out) >= limit:
                    return out
    elif tool_name == "get_menu":
        rest = result.get("restaurant") or {}
        rid = rest.get("id") if isinstance(rest, dict) else ""
        rname = rest.get("name") if isinstance(rest, dict) else ""
        for d in result.get("dishes") or []:
            if not isinstance(d, dict) or not d.get("id"):
                continue
            out.append(
                {
                    "index": len(out) + 1,
                    "id": str(d.get("id")),
                    "name": str(d.get("name") or ""),
                    "restaurant_id": str(rid or ""),
                    "restaurant_name": str(rname or ""),
                    "price": str(d.get("price") or ""),
                    "veg_type": str(d.get("veg_type") or ""),
                    "jain_friendly": d.get("jain_friendly"),
                    "spice_level": d.get("spice_level"),
                    "allergens": list(d.get("allergens") or []),
                }
            )
            if len(out) >= limit:
                return out
    return out


def resolve_shown_item_reference(
    user_message: str,
    shown_items: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Resolve ordinal ('the second one') or dish-name ('jalebi is fine') against last_shown_items."""
    if not user_message or not shown_items:
        return None
    m = _ORDINAL_REF_RE.search(user_message)
    if m:
        idx = _ORDINAL_MAP.get(m.group(1).lower())
        if idx is not None:
            for item in shown_items:
                if item.get("index") == idx:
                    return item
            return None
    low = user_message.lower()
    best: dict[str, Any] | None = None
    best_len = 0
    for item in shown_items:
        dname = str(item.get("name") or "").strip().lower()
        if not dname:
            continue
        if dname in low and len(dname) > best_len:
            best = item
            best_len = len(dname)
    return best


def format_last_shown_items_context(shown_items: list[dict[str, Any]]) -> str:
    """Render compact numbered last_shown_items block for LLM context."""
    if not shown_items:
        return ""
    lines = [
        "Last shown items (follow-ups like 'the first one', 'the second one', or dish names refer to these exact items):"
    ]
    for it in shown_items[:8]:
        lines.append(
            f"  {it.get('index')}. dish_id={it.get('id')} | {it.get('name')} | "
            f"{it.get('restaurant_name')} ({it.get('restaurant_id')}) | Rs {it.get('price')} | "
            f"{it.get('veg_type')} | spice={it.get('spice_level')} | allergens={it.get('allergens', [])}"
        )
    return "\n".join(lines)


_RECIPE_GUESS_RE = re.compile(
    r"\b(made\s+with\s+(?:dairy|milk|ghee|curd|cream|butter)|contains?\s+(?:ghee|curd)|"
    r"non[-\s]?veg\s+diet\s*(?:violation|mismatch)?|doesn't\s+fit\s+a\s+non[-\s]?veg\s+diet|"
    r"gh[ei]+\s+aur\s+dahi|dahi\s+aur\s+ghee)\b",
    re.I,
)
_VAGUE_ORDER_IT_RE = re.compile(
    r"^(?:(?:it(?:'?s)?\s+)?fine[\s,]*)?(?:just\s+|please\s+|go\s+ahead\s+(?:and\s+)?)?(?:order|add|book|get)\s+(?:it|that|one)$",
    re.I,
)
_CATALOG_DISH_NAMES_CACHE: set[str] | None = None


def _get_catalog_dish_names() -> set[str]:
    """Lazily load lowercased dish names from dishes.json for grounding checks."""
    global _CATALOG_DISH_NAMES_CACHE
    if _CATALOG_DISH_NAMES_CACHE is not None:
        return _CATALOG_DISH_NAMES_CACHE
    names: set[str] = set()
    dishes_path = Path(__file__).resolve().parent / "data" / "twiggy_genie_v1" / "dishes.json"
    if dishes_path.exists():
        try:
            raw = json.loads(dishes_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for row in raw:
                    if isinstance(row, dict) and isinstance(row.get("name"), str):
                        n = row["name"].strip().lower()
                        # Strip size suffix like "(Regular)" for substring checks.
                        base = re.sub(r"\s*\([^)]*\)\s*$", "", n).strip()
                        if len(base) >= 5:
                            names.add(base)
                        if len(n) >= 5:
                            names.add(n)
        except Exception:
            pass
    _CATALOG_DISH_NAMES_CACHE = names
    return names


def render_options_list(
    shown_items: list[dict[str, Any]],
    *,
    header: str | None = None,
) -> str:
    """Render a grounded numbered options list strictly from tool results."""
    if not shown_items:
        return "No matching safe dishes were returned by the menu search."
    lines: list[str] = [header or "Here are safe options from current menus:"]
    for idx, it in enumerate(shown_items[:8], start=1):
        name = it.get("name") or it.get("id") or "Dish"
        rest = it.get("restaurant_name") or it.get("restaurant_id") or ""
        price = it.get("price") or ""
        veg = it.get("veg_type") or ""
        spice = it.get("spice_level")
        algs = it.get("allergens") or []
        meta: list[str] = []
        if rest:
            meta.append(str(rest))
        if price:
            meta.append(f"Rs {price}")
        if veg:
            meta.append(str(veg))
        if spice is not None:
            meta.append(f"spice {spice}")
        meta.append(f"allergens: {', '.join(algs) if algs else 'none'}")
        lines.append(f"{idx}. {name} — " + " | ".join(meta))
    lines.append("Which numbered option would you like to add?")
    return "\n".join(lines)


def find_ungrounded_dish_mentions(
    reply_text: str,
    shown_items: list[dict[str, Any]],
    *,
    catalog_dish_names: set[str] | None = None,
) -> list[str]:
    """Return sorted dish names mentioned in reply_text that never appeared in shown_items."""
    if not reply_text or not reply_text.strip():
        return []
    low = reply_text.lower()
    allowed_names: set[str] = set()
    for it in shown_items:
        n = str(it.get("name") or "").strip().lower()
        if n:
            allowed_names.add(n)
            base = re.sub(r"\s*\([^)]*\)\s*$", "", n).strip()
            if base:
                allowed_names.add(base)

    candidates = catalog_dish_names if catalog_dish_names is not None else _get_catalog_dish_names()
    found: set[str] = set()
    for cand in sorted(candidates, key=len, reverse=True):
        c_low = cand.strip().lower()
        if not c_low or len(c_low) < 5:
            continue
        if c_low in allowed_names:
            continue
        # Skip if candidate is a substring of any allowed dish name.
        if any(c_low in a for a in allowed_names):
            continue
        if re.search(rf"\b{re.escape(c_low)}\b", low):
            found.add(c_low)
    return sorted(found)


def format_data_refusal(
    *,
    query_label: str,
    city: str | None = None,
    allergens: list[str] | None = None,
    max_total: Decimal | None = None,
    max_eta: int | None = None,
    alternatives: list[dict[str, Any]] | None = None,
) -> str:
    """Build a strictly data-driven refusal message (no recipe guesses) with real alternatives."""
    adjectives: list[str] = []
    for alg in (allergens or []):
        label = _ALLERGEN_CHIP_LABELS.get(alg, f"{alg.replace('_', ' ')}-free").lower()
        if label not in adjectives:
            adjectives.append(label)
    desc = " ".join(adjectives + [query_label.strip()]).strip() if query_label else "matching dish"
    msg = f"No {desc} is available on menus"
    if city:
        msg += f" in {city}"
    limits: list[str] = []
    if max_total is not None:
        limits.append(f"Rs {_fmt_rupees_short(max_total)}")
    if max_eta is not None:
        limits.append(f"{int(max_eta)} min")
    if limits:
        msg += " under your limits (" + ", ".join(limits) + ")"
    msg += "."
    if alternatives:
        msg += "\n\n" + render_options_list(
            alternatives, header="Here are safe alternatives from current menus under your limits:"
        )
    return msg


def is_vague_order_it_followup(text: str) -> bool:
    """Return True for vague post-refusal follow-ups like 'it fine order it'."""
    if not text or not isinstance(text, str):
        return False
    norm = re.sub(r"[.!]+", "", text.strip().lower()).strip()
    return bool(norm) and bool(_VAGUE_ORDER_IT_RE.fullmatch(norm))


def post_refusal_clarify_question(shown_items: list[dict[str, Any]]) -> str:
    """Return exactly ONE question asking which listed option the user means."""
    if shown_items:
        names = ", ".join(
            f"{it.get('index', i + 1)}. {it.get('name')}"
            for i, it in enumerate(shown_items[:4])
        )
        return f"Which listed option would you like me to add ({names})?"
    return "Which available dish from the menu would you like me to search for?"


_NO_MATCH_CLAIM_RE = re.compile(
    r"(couldn['’]?t find|could not find|didn['’]?t find|did not find|can['’]?t find|cannot find|"
    r"unable to find|not able to find|not finding any|don['’]?t see any|do not see any|"
    r"no\s+(?:[a-z0-9\-]+\s+){0,5}(?:found|available|match(?:es|ing)?|options?)|"
    r"nothing\s+found|not\s+available|no\s+safe\s+(?:option|dish|restaurant)|"
    r"koi\s+[^.?!]{0,40}nahi\s+mil|available\s+nahi|nahi\s+mil\s+rah)",
    re.I,
)


def ground_reply_to_tool_results(
    reply_text: str,
    shown_items: list[dict[str, Any]],
    *,
    user_message: str,
    query_label: str | None = None,
    catalog_dish_names: set[str] | None = None,
    city: str | None = None,
    allergens: list[str] | None = None,
    max_total: Decimal | None = None,
    max_eta: int | None = None,
    alternatives: list[dict[str, Any]] | None = None,
) -> str:
    """Enforce grounding, neutral tone, and script fidelity in code."""
    cleaned = sanitize_bot_tone(reply_text or "")
    bad_script = is_wrong_script_reply(user_message, cleaned)
    recipe_guess = bool(_RECIPE_GUESS_RE.search(cleaned))
    ungrounded = find_ungrounded_dish_mentions(
        cleaned, shown_items, catalog_dish_names=catalog_dish_names
    )
    false_refusal = bool(shown_items) and bool(_NO_MATCH_CLAIM_RE.search(cleaned))
    menu_question_instead_of_options = (
        bool(shown_items)
        and "?" in cleaned
        and not any(str(it.get("name") or "").lower() in cleaned.lower() for it in shown_items if it.get("name"))
    )

    if bad_script or recipe_guess or ungrounded or false_refusal or menu_question_instead_of_options:
        if shown_items:
            return render_options_list(shown_items)
        return format_data_refusal(
            query_label=query_label or "matching option",
            city=city,
            allergens=allergens,
            max_total=max_total,
            max_eta=max_eta,
            alternatives=alternatives,
        )
    return cleaned


def extract_chat_safety_constraints(user_message: str) -> tuple[list[str], str | None]:
    """Deterministically extract allergen exclusions and stricter diet statements from chat text.

    Maps cashew/almond/walnut (and kaju/badam/akhrot) to tree_nut, handles
    comma lists, 'allergic to X and Y', 'I can't eat X', 'X makes me sick',
    Hinglish ('moongfali mat daalna'), negations, and preserves unrecognised
    allergens so guardrails fail closed.
    """
    if not user_message or not isinstance(user_message, str):
        return [], None

    text = user_message.strip()
    # Mask negated allergy statements first so e.g. "I don't have a peanut allergy"
    # or "not allergic to dairy or soy" never add allergens.
    sanitized = _NEGATED_ALLERGY_CLAUSE_RE.sub(" ", text)

    found_allergens: list[str] = []

    def _add(term: str) -> None:
        if term and term not in _NON_ALLERGEN_WORDS and term not in found_allergens:
            found_allergens.append(term)

    for pat in _EXPLICIT_LIST_CLAUSE_PATTERNS:
        for match in pat.finditer(sanitized):
            prefix = sanitized[max(0, match.start() - 20) : match.start()]
            if _NEGATED_ALLERGY_PREFIX_RE.search(prefix):
                continue
            for item in _split_allergen_candidates(match.group(1), allow_unknown=True):
                _add(item)

    for pat in _CASUAL_LIST_CLAUSE_PATTERNS:
        for match in pat.finditer(sanitized):
            prefix = sanitized[max(0, match.start() - 20) : match.start()]
            if _NEGATED_ALLERGY_PREFIX_RE.search(prefix):
                continue
            for item in _split_allergen_candidates(match.group(1), allow_unknown=False):
                if item in PERSISTABLE_ALLERGENS:
                    _add(item)

    for pat in _EXPLICIT_SINGLE_PATTERNS:
        for match in pat.finditer(sanitized):
            prefix = sanitized[max(0, match.start() - 20) : match.start()]
            if _NEGATED_ALLERGY_PREFIX_RE.search(prefix):
                continue
            raw_term = re.sub(r"\s+", " ", match.group(1).strip().lower())
            if raw_term in _NON_ALLERGEN_WORDS:
                continue
            mapped = _ALLERGEN_TERM_MAP.get(raw_term, raw_term)
            _add(mapped)

    for pat in _CASUAL_SINGLE_PATTERNS:
        for match in pat.finditer(sanitized):
            prefix = sanitized[max(0, match.start() - 20) : match.start()]
            if _NEGATED_ALLERGY_PREFIX_RE.search(prefix):
                continue
            raw_term = re.sub(r"\s+", " ", match.group(1).strip().lower())
            if raw_term in _NON_ALLERGEN_WORDS:
                continue
            mapped = _ALLERGEN_TERM_MAP.get(raw_term)
            if mapped and mapped in PERSISTABLE_ALLERGENS:
                _add(mapped)

    low = text.lower()
    stricter_diet: str | None = None
    if re.search(r"(?<!not\s)(?<!no\s)\bjain\b", low) and not re.search(r"\bnot\s+jain\b", low):
        stricter_diet = "jain"
    elif (
        re.search(
            r"\b(?:i(?:'m|\s+am)\s+vegetarian|veg\s+only|only\s+veg|pure\s+veg|sirf\s+veg|make\s+it\s+veg|vegetarian\s+only|strictly\s+veg)\b",
            low,
        )
        and not re.search(r"\bnon[\s-]?veg(?:etarian)?\b", low)
    ):
        stricter_diet = "veg"
    elif re.search(r"\b(?:i(?:'m|\s+am)\s+eggetarian|eggetarian\s+only)\b", low):
        stricter_diet = "eggetarian"

    return merge_effective_allergens([], found_allergens), stricter_diet


def _normalize_reply(text: str) -> str:
    return re.sub(r"[.!,\s]+", " ", text.strip().lower()).strip()


def is_clear_yes(text: str) -> bool:
    """Return True ONLY for an unambiguous whole-message yes/confirm (English or Hinglish)."""
    if "?" in text:
        return False
    norm = _normalize_reply(text)
    if not norm or len(norm.split()) > 8 or _NEGATION_OR_HEDGE_WORDS.search(norm):
        return False
    return norm in _CLEAR_YES_PHRASES


def is_clear_no(text: str) -> bool:
    """Return True ONLY for an unambiguous whole-message no/cancel (English or Hinglish)."""
    norm = _normalize_reply(text)
    return bool(norm) and norm in _CLEAR_NO_PHRASES


_AMBIGUOUS_YES_PHRASES = frozenset(
    {
        "ok",
        "okay",
        "okk",
        "k",
        "kk",
        "sure",
        "fine",
        "ha",
        "alright",
        "all right",
        "y",
    }
)


def is_ambiguous_yes(text: str) -> bool:
    """Return True for casual acknowledgments ('ok', 'okay', 'sure', 'fine', 'ha') that must NOT place an order."""
    if not text or not isinstance(text, str):
        return False
    norm = _normalize_reply(text)
    return bool(norm) and norm in _AMBIGUOUS_YES_PHRASES


def ambiguous_yes_prompt(*, hinglish: bool = False) -> str:
    """Ask the user to explicitly press Yes or type 'yes' without placing the order."""
    if hinglish:
        return 'Order confirm karne ke liye please **Yes** button dabayein ya "yes" likhein.'
    return 'To place this order, please press the Yes button or type "yes".'


_EDIT_TURN_RE = re.compile(
    r"\b(swap|replace|change|remove|delete|drop|make\s+it|double|triple|instead|less\s+spicy|more\s+spicy|milder|spicier|update|add\s+one\s+more|qty|quantity)\b",
    re.I,
)


def is_edit_turn(text: str) -> bool:
    """Return True when the message looks like a cart edit/swap follow-up turn."""
    if not text or not isinstance(text, str):
        return False
    return bool(_EDIT_TURN_RE.search(text))


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentence-level chunks preserving exact concatenation."""
    if not text:
        return []
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.end()
        chunk = text[start:end]
        if chunk:
            parts.append(chunk)
        start = end
    tail = text[start:]
    if tail:
        parts.append(tail)
    return parts or [text]


_VAGUE_REQUEST_EXACT = frozenset(
    {
        "something nice",
        "something good",
        "something tasty",
        "something yummy",
        "something",
        "anything",
        "anything good",
        "anything nice",
        "surprise me",
        "recommend something",
        "suggest something",
        "food",
        "lunch",
        "dinner",
        "breakfast",
        "snacks",
        "snack",
        "im hungry",
        "i am hungry",
        "i'm hungry",
        "hungry",
        "get me food",
        "order food",
        "kuch accha",
        "kuch achha",
        "kuch khana",
        "kuch khaana",
        "kuch badhiya",
        "kuch bhi",
        "bhook lagi hai",
        "bhookh lagi hai",
    }
)
_CONTEXTLESS_CART_EDIT_PHRASES = frozenset(
    {
        "make it two",
        "make it 2",
        "make it three",
        "make it 3",
        "double it",
        "remove that",
        "remove it",
        "delete that",
        "delete it",
        "swap it",
        "swap that",
        "change it",
        "change that",
    }
)


def is_vague_request(text: str, *, cart_empty: bool = True) -> bool:
    """Return True when a request is deterministically too vague to search or mutate the cart."""
    if not text or not isinstance(text, str):
        return False
    norm = _normalize_reply(text).replace("’", "'")
    if not norm:
        return False
    if norm in _VAGUE_REQUEST_EXACT:
        return True
    if cart_empty and norm in _CONTEXTLESS_CART_EDIT_PHRASES:
        return True
    return False


def clarifying_question_for(
    text: str,
    *,
    hinglish: bool = False,
    cart_empty: bool = True,
) -> str:
    """Return EXACTLY ONE clarifying question matching the user's language."""
    norm = _normalize_reply(text).replace("’", "'")
    if cart_empty and norm in _CONTEXTLESS_CART_EDIT_PHRASES:
        if hinglish:
            return "Aapka cart abhi khaali hai — aap kaunsa dish add karna chahte hain?"
        return "Your cart is currently empty — which dish would you like to add?"
    if hinglish:
        return "Aapko kaunsa cuisine, spice level, ya budget pasand hoga?"
    return "What cuisine, spice level, or budget are you in the mood for?"


