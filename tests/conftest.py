# tests/conftest.py
"""
Integration-tier fixtures for the HARA backend.

SEAMS (how each external dependency is neutralized) — mirrors the RBD pattern:

  DB      Real mongo:7.0 via testcontainers (session-scoped container).
          get_database() resolves db.client[settings.MONGODB_DATABASE], and
          db.client is normally set by connect_to_mongo() in the lifespan — which
          ASGITransport SKIPS. So the per-test `db` fixture points settings at the
          container and RECREATES the motor client inside the test's running loop
          (motor binds to the running loop; reusing a client across asyncio loops
          raises "attached to a different loop"). DB dropped between tests.

  Auth    Only app/api/v1/hara.py depends on auth, via get_mongo_user_id (which
          itself depends on verify_supabase_token + a db.users lookup/create).
          We override get_mongo_user_id directly → short-circuits the whole chain,
          returning a fixed mongo id. Overriding the leaf token verifier instead
          would still run the user lookup, which we don't want.

  Webhook trigger_hara_update_webhook early-returns when COLLABORATION_BACKEND_URL
          is falsy (read at call time). We blank it → every router's webhook call
          is a no-op, no import-binding games needed.

  RAG     _fetch_rag_context early-returns ("", []) when RAG_ENABLED is False
          (read at call time). We disable it → generation runs zero-shot.

  LLM     Five construction sites (4 async AsyncAnthropic imported into their own
          module namespaces + 1 sync anthropic.Anthropic). We patch all five to the
          fakes in tests/integration/fake_anthropic.py, driven by one per-test
          AnthropicHandler. ANTHROPIC_API_KEY is set non-empty so the _get_client /
          get_anthropic_client guards pass.

Scope: unit tier (tests/unit) needs none of this and must stay Docker-free, so
these fixtures live here at tests/ root but the container only spins up when an
integration test actually requests the `db`/`client` fixtures.
"""

import asyncio
import uuid

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from motor.motor_asyncio import AsyncIOMotorClient

# Ensure test-friendly settings BEFORE app modules read them at import time.
from app.config import settings

settings.ANTHROPIC_API_KEY = "test-key-not-real"      # LLM guards require truthy
settings.COLLABORATION_BACKEND_URL = ""               # webhook no-op
settings.RAG_ENABLED = False                          # zero-shot generation

import app.db as app_db
from app.deps import get_mongo_user_id
from app.main import app

from tests.integration.fake_anthropic import (
    AnthropicHandler,
    FakeAsyncAnthropic,
    FakeSyncAnthropic,
    set_handler,
)


PREFIX = "/api/v1"                         # base API prefix
FAKE_MONGO_USER_ID = "507f1f77bcf86cd799439011"   # valid ObjectId hex


# =============================================================================
# CONTAINER (session-scoped) — only started when an integration test needs it
# =============================================================================

@pytest.fixture(scope="session")
def mongo_container():
    from testcontainers.mongodb import MongoDbContainer

    with MongoDbContainer("mongo:7.0") as container:
        yield container


@pytest.fixture(scope="session")
def mongo_uri(mongo_container) -> str:
    return mongo_container.get_connection_url()


# =============================================================================
# PER-TEST DATABASE — fresh motor client on the running loop, dropped DB
# =============================================================================

@pytest_asyncio.fixture
async def db(mongo_uri):
    """Point settings at the container and recreate the motor client inside THIS
    test's event loop. Yields the motor database handle. Drops the DB after."""
    db_name = f"hara_test_{uuid.uuid4().hex[:8]}"

    settings.MONGODB_URL = mongo_uri
    settings.MONGODB_DATABASE = db_name

    # Recreate under the running loop — do NOT reuse a client across tests/loops.
    client = AsyncIOMotorClient(mongo_uri)
    app_db.db.client = client

    try:
        yield client[db_name]
    finally:
        await client.drop_database(db_name)
        client.close()
        app_db.db.client = None


# =============================================================================
# LLM HANDLER — per-test dispatcher; patches all five construction sites
# =============================================================================

@pytest.fixture
def anthropic(monkeypatch) -> AnthropicHandler:
    """Install a fresh AnthropicHandler and patch every Anthropic construction
    site to the fakes. Tests register rules on the returned handler."""
    handler = AnthropicHandler()
    set_handler(handler)

    # 4 async sites: patch the AsyncAnthropic *name* in each importing module.
    for module_path in (
        "app.api.v1.hara_mapping",
        "app.services.acceptance_criteria_service",
        "app.services.risk_assessment_service",
        "app.services.text_quality",
    ):
        monkeypatch.setattr(f"{module_path}.AsyncAnthropic", FakeAsyncAnthropic)

    # 1 sync site: hara_image_processor does `import anthropic` then
    # anthropic.Anthropic(...) inside __init__ → patch at source.
    monkeypatch.setattr("anthropic.Anthropic", FakeSyncAnthropic)

    yield handler
    set_handler(None)


# =============================================================================
# HTTP CLIENT — ASGITransport + auth override
# =============================================================================

@pytest_asyncio.fixture
async def client(db):
    """AsyncClient bound to the app via ASGITransport, with auth overridden.

    Depends on `db` so the DB seam is active for every request. LLM patching is
    NOT auto-applied — request the `anthropic` fixture in tests that hit the LLM,
    so a test that unexpectedly calls out is caught by the no-handler assertion."""
    app.dependency_overrides[get_mongo_user_id] = lambda: FAKE_MONGO_USER_ID

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest.fixture
def user_id() -> str:
    return FAKE_MONGO_USER_ID