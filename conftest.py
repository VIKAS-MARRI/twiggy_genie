"""Shared pytest fixtures for live uvicorn + Streamable HTTP /mcp tests.

MCPServer's StreamableHTTPSessionManager can only run once per process, so a
single session-scoped server serves both test_mcp.py and test_genie.py.
"""

from __future__ import annotations

import socket
import threading
import time
from datetime import datetime

import httpx2
import pytest
import uvicorn

import genie
import mcp_server
from guardrails import IST
from main import app


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: slow tests that hit live Neon Postgres or local HTTP/MCP servers",
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def shared_live_server_url():
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    orig_clock = mcp_server._clock_provider
    orig_mcp_url = genie._mcp_url_provider
    mcp_server._clock_provider = lambda: datetime(2026, 12, 21, 12, 0, tzinfo=IST)
    genie._mcp_url_provider = lambda: f"{base_url}/mcp"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with httpx2.Client(timeout=1.0) as c:
                if c.get(f"{base_url}/openapi.json").status_code == 200:
                    break
        except Exception:
            time.sleep(0.1)
    else:
        server.should_exit = True
        mcp_server._clock_provider = orig_clock
        genie._mcp_url_provider = orig_mcp_url
        raise RuntimeError("Live uvicorn server failed to start in time")

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        mcp_server._clock_provider = orig_clock
        genie._mcp_url_provider = orig_mcp_url
        genie._llm_provider = None
