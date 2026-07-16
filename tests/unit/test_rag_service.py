# tests/unit/test_rag_service.py
"""
Tests for app/services/rag_service._fetch_rag_context.

LOWEST-ASSURANCE TIER — flagged honestly: this covers an external RAG-microservice
HTTP client that is DISABLED in the shipped test config (RAG_ENABLED=False). These
tests monkeypatch settings ON and stub httpx.AsyncClient to exercise the
payload-building, response-parsing, and graceful-degradation branches. They verify
transport plumbing (JSON payload shape, timeout/error fallback), NOT HARA domain
logic. The function never raises — every failure path returns ("", []).

httpx is stubbed at the source module (app.services.rag_service.httpx) with a fake
async-context-manager AsyncClient whose .post captures json=/headers= for
assertion and returns a fake response with a no-op raise_for_status() and a canned
.json(). TimeoutException/generic-Exception paths use a raising fake.
"""

import httpx
import pytest

import app.services.rag_service as rag
from app.services.rag_service import _fetch_rag_context

pytestmark = pytest.mark.asyncio


# =============================================================================
# Fakes
# =============================================================================

class _FakeResponse:
    def __init__(self, data: dict, raise_status: bool = False):
        self._data = data
        self._raise_status = raise_status

    def raise_for_status(self):
        if self._raise_status:
            raise httpx.HTTPStatusError("boom", request=None, response=None)

    def json(self):
        return self._data


class _FakeAsyncClient:
    """Async-context-manager stub. Records the last POST's json/headers on the
    class so tests can assert the payload branch."""
    last_json = None
    last_headers = None
    last_url = None

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None, headers=None):
        type(self).last_url = url
        type(self).last_json = json
        type(self).last_headers = headers
        return _FakeResponse(self._response_data)

    # set per-test
    _response_data: dict = {}


def _install_client(monkeypatch, response_data: dict):
    """Patch httpx.AsyncClient at the source module to a fake returning
    response_data; reset the captured fields."""
    _FakeAsyncClient.last_json = None
    _FakeAsyncClient.last_headers = None
    _FakeAsyncClient.last_url = None
    _FakeAsyncClient._response_data = response_data
    monkeypatch.setattr(rag.httpx, "AsyncClient", _FakeAsyncClient)


def _enable_rag(monkeypatch, *, url="http://rag.internal", secret=None):
    monkeypatch.setattr(rag.settings, "RAG_ENABLED", True)
    monkeypatch.setattr(rag.settings, "RAG_SERVICE_URL", url)
    monkeypatch.setattr(rag.settings, "INTERNAL_SECRET", secret)


# =============================================================================
# Disabled / no-URL guards (the branches that actually run as-shipped)
# =============================================================================

async def test_rag_disabled_returns_empty(monkeypatch):
    monkeypatch.setattr(rag.settings, "RAG_ENABLED", False)
    out = await _fetch_rag_context("h", "d", "s")
    assert out == ("", [])


async def test_rag_no_url_returns_empty(monkeypatch):
    monkeypatch.setattr(rag.settings, "RAG_ENABLED", True)
    monkeypatch.setattr(rag.settings, "RAG_SERVICE_URL", "")
    out = await _fetch_rag_context("h", "d", "s")
    assert out == ("", [])


# =============================================================================
# Payload branches (iso21448 vs iso26262)
# =============================================================================

async def test_payload_iso21448_branch(monkeypatch):
    _enable_rag(monkeypatch)
    _install_client(monkeypatch, {"context_block": "ctx", "chunks": [{"x": 1}],
                                  "chunks_returned": 1})
    ctx, chunks = await _fetch_rag_context(
        "Unintended accel", "brake fault", "highway cruise", standard="iso21448")
    assert ctx == "ctx"
    assert chunks == [{"x": 1}]
    body = _FakeAsyncClient.last_json
    assert body["standard"] == "iso21448"
    assert "parts" not in body
    assert body["caller"] == "hara"
    assert "ISO 21448 SOTIF" in body["query"]


async def test_payload_iso26262_branch(monkeypatch):
    _enable_rag(monkeypatch)
    _install_client(monkeypatch, {"context_block": "ctx", "chunks": [],
                                  "chunks_returned": 0})
    await _fetch_rag_context("h", "d", "s")   # default standard=iso26262
    body = _FakeAsyncClient.last_json
    assert body["parts"] == [1, 3]
    assert "standard" not in body
    assert "ISO 26262 Part 3" in body["query"]


# =============================================================================
# Header branch (INTERNAL_SECRET set vs not)
# =============================================================================

async def test_internal_secret_header_added(monkeypatch):
    _enable_rag(monkeypatch, secret="s3cr3t")
    _install_client(monkeypatch, {"context_block": "ctx", "chunks": []})
    await _fetch_rag_context("h", "d", "s")
    assert _FakeAsyncClient.last_headers.get("X-Internal-Secret") == "s3cr3t"


async def test_no_secret_no_header(monkeypatch):
    _enable_rag(monkeypatch, secret=None)
    _install_client(monkeypatch, {"context_block": "ctx", "chunks": []})
    await _fetch_rag_context("h", "d", "s")
    assert "X-Internal-Secret" not in _FakeAsyncClient.last_headers


# =============================================================================
# Response parsing branches
# =============================================================================

async def test_timed_out_returns_empty(monkeypatch):
    _enable_rag(monkeypatch)
    _install_client(monkeypatch, {"context_block": "ignored", "chunks": [{"x": 1}],
                                  "timed_out": True})
    out = await _fetch_rag_context("h", "d", "s")
    assert out == ("", [])   # timed_out short-circuits before returning context


async def test_context_block_present_returns_it(monkeypatch):
    _enable_rag(monkeypatch)
    long_ctx = "A" * 1000   # >800 → exercises the preview truncation branch
    _install_client(monkeypatch, {"context_block": long_ctx, "chunks": [{"c": 1}],
                                  "chunks_returned": 3})
    ctx, chunks = await _fetch_rag_context("h", "d", "s")
    assert ctx == long_ctx
    assert chunks == [{"c": 1}]


async def test_empty_context_block_zero_shot_branch(monkeypatch):
    _enable_rag(monkeypatch)
    _install_client(monkeypatch, {"context_block": "", "chunks": []})
    ctx, chunks = await _fetch_rag_context("h", "d", "s")
    assert ctx == ""
    assert chunks == []


# =============================================================================
# Failure fallbacks (never raises)
# =============================================================================

async def test_timeout_exception_returns_empty(monkeypatch):
    _enable_rag(monkeypatch)

    class _TimeoutClient(_FakeAsyncClient):
        async def post(self, *a, **k):
            raise httpx.TimeoutException("slow")
    monkeypatch.setattr(rag.httpx, "AsyncClient", _TimeoutClient)

    out = await _fetch_rag_context("h", "d", "s")
    assert out == ("", [])


async def test_generic_exception_returns_empty(monkeypatch):
    _enable_rag(monkeypatch)

    class _BoomClient(_FakeAsyncClient):
        async def post(self, *a, **k):
            raise RuntimeError("connection refused")
    monkeypatch.setattr(rag.httpx, "AsyncClient", _BoomClient)

    out = await _fetch_rag_context("h", "d", "s")
    assert out == ("", [])