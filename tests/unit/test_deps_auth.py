# tests/unit/test_deps_auth.py
"""
Unit tests for app/deps.verify_supabase_token.

TWO TIERS:
  - Header validation (missing / non-bearer / malformed) — PURE security guards,
    no external dependency. These are the real value: they pin the auth gate's
    rejection of unauthenticated and malformed requests.
  - Supabase-call arms (success / no-user / SDK-exception) — LOWEST-ASSURANCE tier,
    flagged honestly: verify_supabase_token is bypassed in every integration test
    via app.dependency_overrides (the suite's auth seam). These mock the external
    supabase SDK to exercise the token-exchange plumbing and confirm the
    `except HTTPException: raise` ordering does NOT swallow a legitimate 401 into a
    500. Transport-tier, not HARA domain logic.

The `from supabase import create_client` inside the function body is patched at the
supabase package (supabase.create_client) before the call.
"""

import sys
import types

import pytest
from fastapi import HTTPException

import app.deps as deps
from app.deps import verify_supabase_token

pytestmark = pytest.mark.asyncio


# =============================================================================
# Header validation — PURE, no mocks
# =============================================================================

async def test_missing_authorization_401():
    with pytest.raises(HTTPException) as exc:
        await verify_supabase_token(authorization=None)
    assert exc.value.status_code == 401


async def test_non_bearer_scheme_401():
    with pytest.raises(HTTPException) as exc:
        await verify_supabase_token(authorization="Basic abc123")
    assert exc.value.status_code == 401


async def test_malformed_header_single_token_401():
    """A header with no space → .split() yields one item → ValueError → 401."""
    with pytest.raises(HTTPException) as exc:
        await verify_supabase_token(authorization="justonetoken")
    assert exc.value.status_code == 401


# =============================================================================
# Supabase-call arms — external SDK stubbed (lowest-assurance tier)
# =============================================================================

def _install_supabase(monkeypatch, *, user=None, raises=None):
    """Patch supabase.create_client to return a fake client whose
    auth.get_user(token) returns an object with .user=user, or raises."""
    class _AuthNS:
        def get_user(self, token):
            if raises is not None:
                raise raises
            return types.SimpleNamespace(user=user)

    class _FakeClient:
        auth = _AuthNS()

    def _create_client(url, key):
        return _FakeClient()

    fake_mod = types.ModuleType("supabase")
    fake_mod.create_client = _create_client
    fake_mod.Client = _FakeClient
    monkeypatch.setitem(sys.modules, "supabase", fake_mod)


async def test_valid_token_returns_user(monkeypatch):
    user = types.SimpleNamespace(id="u-123", email="u@x.com")
    _install_supabase(monkeypatch, user=user)
    out = await verify_supabase_token(authorization="Bearer goodtoken")
    assert out == {"id": "u-123", "email": "u@x.com"}


async def test_no_user_in_response_401(monkeypatch):
    _install_supabase(monkeypatch, user=None)   # response.user falsy → 401
    with pytest.raises(HTTPException) as exc:
        await verify_supabase_token(authorization="Bearer sometoken")
    assert exc.value.status_code == 401


async def test_sdk_exception_becomes_401(monkeypatch):
    """get_user raising a generic error → wrapped as 401 (not 500)."""
    _install_supabase(monkeypatch, raises=RuntimeError("network down"))
    with pytest.raises(HTTPException) as exc:
        await verify_supabase_token(authorization="Bearer sometoken")
    assert exc.value.status_code == 401


async def test_internal_401_not_swallowed_to_500(monkeypatch):
    """The no-user path raises HTTPException(401); the `except HTTPException: raise`
    arm must let it through unchanged — NOT re-wrap it as a different code. Pins the
    ordering that bit the collaboration backend."""
    _install_supabase(monkeypatch, user=None)
    with pytest.raises(HTTPException) as exc:
        await verify_supabase_token(authorization="Bearer x")
    assert exc.value.status_code == 401   # 401 preserved, not 500