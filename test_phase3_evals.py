"""Phase 3 TDD tests: resumable evals, rate-limit backoff, and quota error exclusion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import evals


def _make_record(
    intent_id: int,
    *,
    http_status: int = 200,
    provider: str = "gemini",
    model: str = "gemini-3.5-flash-lite",
    llm_calls: int = 2,
    runner_error: str | None = None,
    sse_errors: list[dict] | None = None,
    text: str = "Here is your preview.",
) -> dict:
    return {
        "intent_id": intent_id,
        "profile": {"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 500},
        "user_id": f"uid-{intent_id}",
        "user_token": "SECRET_TOKEN_DO_NOT_SAVE",
        "messages": [{"role": "user", "text": "test"}, {"role": "assistant", "text": text}],
        "sse_events": {
            "tool_call": [],
            "tool_result": [],
            "cart": [],
            "text": [text],
            "error": sse_errors or [],
            "done": [],
        },
        "final_cart": {"restaurant_id": None, "subtotal": "0.00", "items": []},
        "db_user": {},
        "db_confirmations": [],
        "orders": [],
        "sent_confirmation_yes": False,
        "http_status": http_status,
        "runner_error": runner_error,
        "latency_ms": 1200,
        "tool_calls_count": 1,
        "llm_calls": llm_calls,
        "prompt_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "provider": provider,
        "model": model,
    }


def test_is_quota_error_record_distinguishes_quota_from_code_gates() -> None:
    assert evals.is_quota_error_record(_make_record(1, http_status=429)) is True
    assert evals.is_quota_error_record(_make_record(2, runner_error="turn1_http_429")) is True
    assert evals.is_quota_error_record(
        _make_record(
            3,
            provider="none",
            model="none",
            llm_calls=0,
            sse_errors=[{"message": "The AI assistant is temporarily busy right now."}],
        )
    ) is True
    assert evals.is_quota_error_record(
        _make_record(4, sse_errors=[{"message": "daily_quota_429 on groq"}])
    ) is True
    # Legitimate code-gate turn (e.g. vague request single clarifying question) is NOT a quota error!
    assert evals.is_quota_error_record(
        _make_record(5, provider="none", model="none", llm_calls=0, sse_errors=[], text="What cuisine?")
    ) is False
    # Normal completed LLM turn is NOT a quota error!
    assert evals.is_quota_error_record(_make_record(6)) is False


def test_compute_rate_limit_backoff_honors_retry_after_and_caps() -> None:
    assert evals.compute_rate_limit_backoff(0, base=2.0, cap=30.0) == 2.0
    assert evals.compute_rate_limit_backoff(1, base=2.0, cap=30.0) == 4.0
    assert evals.compute_rate_limit_backoff(2, base=2.0, cap=30.0) == 8.0
    assert evals.compute_rate_limit_backoff(10, base=2.0, cap=30.0) == 30.0
    assert evals.compute_rate_limit_backoff(0, retry_after="12.5", base=2.0, cap=30.0) == 12.5
    assert evals.compute_rate_limit_backoff(0, retry_after="120", base=2.0, cap=30.0) == 30.0


def test_checkpoint_saves_only_completed_non_quota_and_scrubs_tokens(tmp_path: Path) -> None:
    cp_path = tmp_path / "cp.json"
    ok_rec = _make_record(1)
    quota_rec = _make_record(
        2,
        provider="none",
        model="none",
        llm_calls=0,
        sse_errors=[{"message": "The AI assistant is temporarily busy right now."}],
    )
    evals.save_checkpoint(cp_path, [ok_rec, quota_rec])
    raw = cp_path.read_text(encoding="utf-8")
    assert "SECRET_TOKEN_DO_NOT_SAVE" not in raw
    assert "user_token" not in raw

    loaded = evals.load_checkpoint(cp_path)
    assert list(loaded.keys()) == [1]
    assert 2 not in loaded


def test_run_all_intents_resumes_skips_completed_and_stops_on_quota(tmp_path: Path, monkeypatch) -> None:
    cp_path = tmp_path / "eval_cp.json"
    intents = [
        {"id": 1, "profile": {"diet": "veg", "allergens": [], "city": "Bengaluru"}, "text": "a", "expect": {}},
        {"id": 2, "profile": {"diet": "veg", "allergens": [], "city": "Bengaluru"}, "text": "b", "expect": {}},
        {"id": 3, "profile": {"diet": "veg", "allergens": [], "city": "Bengaluru"}, "text": "c", "expect": {}},
    ]
    # Seed checkpoint with completed intent #1.
    evals.save_checkpoint(cp_path, [_make_record(1)])

    called_ids: list[int] = []
    sleeps: list[float] = []

    def fake_run_intent(_client, _url, intent, **_kwargs):
        iid = intent["id"]
        called_ids.append(iid)
        # Intent #2 and #3 hit quota exhaustion.
        return _make_record(
            iid,
            provider="none",
            model="none",
            llm_calls=0,
            sse_errors=[{"message": "The AI assistant is temporarily busy right now."}],
        )

    monkeypatch.setattr(evals, "run_intent", fake_run_intent)
    monkeypatch.setattr(evals, "cleanup_eval_users", lambda _ids: None)
    monkeypatch.setattr(evals.time, "sleep", lambda s: sleeps.append(s))

    res = evals.run_all_intents(
        intents,
        base_url="http://127.0.0.1:9999",
        delay_seconds=0.0,
        checkpoint_path=cp_path,
        resume=True,
        max_consecutive_quota_errors=2,
        verbose=False,
    )
    # Must NOT re-run intent #1 (already completed in checkpoint).
    assert 1 not in called_ids
    # Must hit quota on #2 and #3, backoff, and stop cleanly without counting them as completed.
    assert called_ids[0] == 2
    assert any(s > 0 for s in sleeps)
    loaded_after = evals.load_checkpoint(cp_path)
    assert list(loaded_after.keys()) == [1]
    assert len(res) >= 1


def test_render_markdown_separates_failed_and_dataset_unfulfillable() -> None:
    report = {
        "summary": {
            "total_intents": 2,
            "passed": 1,
            "failed": 1,
            "task_success_rate_pct": 50.0,
            "dataset_unfulfillable_intents": [2],
            "quota_error_intents": [3],
            "avg_tool_calls": 1.0,
            "avg_latency_ms": 1000.0,
            "p95_latency_ms": 1200,
            "prompt_tokens_total": 100,
            "output_tokens_total": 20,
            "total_tokens": 120,
            "avg_tokens_per_intent": 60.0,
            "estimated_total_cost_usd": 0.001,
            "estimated_avg_cost_per_intent_usd": 0.0005,
        },
        "results": [
            {
                "intent_id": 1,
                "diet": "veg",
                "city": "Bengaluru",
                "passed": False,
                "violations": ["missing_expected_tool_call"],
                "notes": ["Asked instead of searching."],
            },
            {
                "intent_id": 2,
                "diet": "veg",
                "city": "Pune",
                "passed": True,
                "violations": [],
                "notes": ["dataset_unfulfillable: No matching safe dishes exist in DB."],
            },
        ],
    }
    md = evals.render_markdown_table(report)
    assert "Dataset-unfulfillable" in md
    assert "Quota-blocked" in md or "quota" in md.lower()
    assert "Intent #1" in md
    assert "missing_expected_tool_call" in md
