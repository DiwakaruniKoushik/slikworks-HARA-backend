# tests/unit/test_webhook_helper.py
"""
Unit tests for app/utils/webhook_helper.trigger_hara_update_webhook.

The helper's contract:
  * Reads settings.COLLABORATION_BACKEND_URL at CALL time. When blank/None it
    logs a warning and returns immediately (no HTTP attempt).
  * Otherwise POSTs a camelCase payload to
    {COLLABORATION_BACKEND_URL}/api/v1/webhooks/hara-updated with a 5s timeout.
  * The payload is {projectId, updatedBy, updateType, haraId, **metadata}.
  * Every failure path is SWALLOWED — non-200, ConnectError, TimeoutException,
    and any other Exception are logged, never raised. A webhook problem must
    never break the request that triggered it.

No DB or ASGI app here — httpx.AsyncClient is patched at the webhook_helper
module namespace with a fake async context manager.
"""

import httpx
import pytest

import app.utils.webhook_helper as wh
from app.utils.webhook_helper import trigger_hara_update_webhook

pytestmark = pytest.mark.asyncio


# =============================================================================
# Fakes
# =============================================================================

class _FakeResponse:
    def __init__(self, status_code=200, text="ok"):
        self.status_code = status_code
        self.text = text


class _FakeAsyncClient:
    """Drop-in for httpx.AsyncClient(timeout=...). Records the POST and returns
    a canned response, or raises a canned exception on post()."""
    last_instance = None

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.posts = []
        self._response = _FakeResponse()
        self._raise = None
        _FakeAsyncClient.last_instance = self

    # configured by the test via the factory below
    def _configure(self, response=None, raise_exc=None):
        self._response = response
        self._raise = raise_exc

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None):
        self.posts.append({"url": url, "json": json})
        if self._raise is not None:
            raise self._raise
        return self._response


def _install_client(monkeypatch, *, response=None, raise_exc=None):
    """Patch webhook_helper.httpx.AsyncClient with a factory that produces a
    pre-configured fake client. Returns a holder whose .instance is set after
    the helper constructs the client, so the test can inspect the POST."""
    holder = {"instance": None}

    def _factory(*args, **kwargs):
        c = _FakeAsyncClient(*args, **kwargs)
        c._configure(response=response, raise_exc=raise_exc)
        holder["instance"] = c
        return c

    monkeypatch.setattr(wh.httpx, "AsyncClient", _factory)
    return holder


def _set_url(monkeypatch, value):
    from app.config import settings
    monkeypatch.setattr(settings, "COLLABORATION_BACKEND_URL", value)


# =============================================================================
# Blank-URL early return
# =============================================================================

async def test_blank_url_skips_http(monkeypatch):
    _set_url(monkeypatch, "")
    holder = _install_client(monkeypatch, response=_FakeResponse(200))
    # Should return without constructing/posting anything.
    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="mapping",
        hara_id="H1", metadata={"changeType": "x"},
    )
    assert holder["instance"] is None   # no client ever built


async def test_none_url_skips_http(monkeypatch):
    _set_url(monkeypatch, None)
    holder = _install_client(monkeypatch, response=_FakeResponse(200))
    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="general",
    )
    assert holder["instance"] is None


# =============================================================================
# Send path — success
# =============================================================================

async def test_success_posts_expected_payload(monkeypatch):
    _set_url(monkeypatch, "https://collab.example.com")
    holder = _install_client(monkeypatch, response=_FakeResponse(200, "ok"))

    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="risk_assessment",
        hara_id="HARA-1", metadata={"changeType": "generate_all", "count": 3},
    )
    client = holder["instance"]
    assert client is not None
    assert client.init_kwargs.get("timeout") == 5.0
    assert len(client.posts) == 1
    post = client.posts[0]
    assert post["url"] == "https://collab.example.com/api/v1/webhooks/hara-updated"
    # camelCase payload with metadata merged in
    assert post["json"] == {
        "projectId": "P1",
        "updatedBy": "u@x.com",
        "updateType": "risk_assessment",
        "haraId": "HARA-1",
        "changeType": "generate_all",
        "count": 3,
    }


async def test_success_without_metadata(monkeypatch):
    _set_url(monkeypatch, "https://collab.example.com")
    holder = _install_client(monkeypatch, response=_FakeResponse(200))
    await trigger_hara_update_webhook(
        project_id="P2", user_email="v@x.com", update_type="mapping",
    )
    post = holder["instance"].posts[0]
    assert post["json"] == {
        "projectId": "P2", "updatedBy": "v@x.com",
        "updateType": "mapping", "haraId": None,
    }


# =============================================================================
# Failure paths — all swallowed (never raise)
# =============================================================================

async def test_non_200_is_swallowed(monkeypatch):
    _set_url(monkeypatch, "https://collab.example.com")
    _install_client(monkeypatch, response=_FakeResponse(500, "server error"))
    # Should not raise despite the 500.
    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="mapping", hara_id="H1",
    )


async def test_connect_error_is_swallowed(monkeypatch):
    _set_url(monkeypatch, "https://collab.example.com")
    _install_client(monkeypatch, raise_exc=httpx.ConnectError("refused"))
    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="mapping", hara_id="H1",
    )


async def test_timeout_is_swallowed(monkeypatch):
    _set_url(monkeypatch, "https://collab.example.com")
    _install_client(monkeypatch, raise_exc=httpx.TimeoutException("timed out"))
    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="mapping", hara_id="H1",
    )


async def test_generic_exception_is_swallowed(monkeypatch):
    _set_url(monkeypatch, "https://collab.example.com")
    _install_client(monkeypatch, raise_exc=RuntimeError("unexpected"))
    # The bare `except Exception` branch must catch this too.
    await trigger_hara_update_webhook(
        project_id="P1", user_email="u@x.com", update_type="mapping", hara_id="H1",
    )