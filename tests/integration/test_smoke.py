# tests/integration/test_smoke.py
"""
Smoke tests — prove the integration harness is wired correctly before any
router-specific tests depend on it.

  1. DB fixture round-trips a write against the real container.
  2. App boots under ASGITransport, health endpoint responds, auth override is
     in place (a get_mongo_user_id-guarded route returns without a real token).
  3. The LLM handler patches all five sites: an async and the sync fake both
     resolve through the per-test handler.
"""

import pytest

from tests.integration.fake_anthropic import FakeAsyncAnthropic, FakeSyncAnthropic


pytestmark = pytest.mark.asyncio


# =============================================================================
# 1. DB round-trip
# =============================================================================

async def test_db_fixture_round_trips(db):
    await db.smoke.insert_one({"_id": "x", "v": 1})
    doc = await db.smoke.find_one({"_id": "x"})
    assert doc == {"_id": "x", "v": 1}


async def test_db_is_fresh_per_test(db):
    """The previous test's collection must not leak into this one (DB dropped)."""
    doc = await db.smoke.find_one({"_id": "x"})
    assert doc is None


# =============================================================================
# 2. App boots + health + auth override
# =============================================================================

async def test_health_endpoint(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


async def test_root_endpoint(client):
    resp = await client.get("/")
    assert resp.status_code == 200


async def test_auth_override_active(client, db, user_id):
    """A route guarded by get_mongo_user_id must resolve to the fake id without a
    real Supabase token. list_hara_studies requires an existing project → seed one,
    then confirm the request authenticates and returns an (empty) list."""
    from bson import ObjectId

    project_id = str(ObjectId())
    await db.projects.insert_one({"_id": ObjectId(project_id), "name": "smoke"})

    resp = await client.get(f"/api/v1/projects/{project_id}/hara")
    assert resp.status_code == 200
    assert resp.json() == []


# =============================================================================
# 3. LLM handler patches all five sites
# =============================================================================

async def test_async_fake_routes_through_handler(anthropic):
    anthropic.add(lambda kw: True, json_obj={"ok": True})
    client = FakeAsyncAnthropic(api_key="x")
    msg = await client.messages.create(
        system="s", messages=[{"role": "user", "content": "u"}], model="m", max_tokens=10
    )
    assert msg.content[0].text == '{"ok": true}'
    assert anthropic.call_count == 1


def test_sync_fake_routes_through_handler(anthropic):
    anthropic.add(lambda kw: True, text="SYNC")
    client = FakeSyncAnthropic(api_key="x")
    msg = client.messages.create(
        messages=[{"role": "user", "content": [{"type": "text", "text": "u"}]}],
        model="m", max_tokens=10,
    )
    assert msg.content[0].text == "SYNC"


def test_handler_default_is_empty_json(anthropic):
    client = FakeSyncAnthropic(api_key="x")
    msg = client.messages.create(messages=[], model="m", max_tokens=10)
    assert msg.content[0].text == "{}"
    assert msg.stop_reason == "end_turn"