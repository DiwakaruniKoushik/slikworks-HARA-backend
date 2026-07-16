# tests/integration/test_hara_study.py
"""
Integration tests for app/api/v1/hara.py — HARA study CRUD.

First router-tier file: exercises the auth seam under real requests (this is the
only router depending on get_mongo_user_id) and seeds the projects / hara_studies
collections the rest of the suite builds on. No LLM calls here.

Pinned against source:
  * POST create has NO explicit status_code → FastAPI default 200 (not 201).
  * study_type defaults to "iso26262"; origin defaults to "manual"; version 1;
    status "draft".
  * list_hara_studies HIDES studies whose origin is not in {absent, None, "manual"}
    (e.g. origin="requirements").
  * get_hara_study returns a raw dict with a vehicleInfo sub-object (built from
    hara_vehicle_info), not a HARAResponse.
  * delete cascades hara_vehicle_info / hara_operating_scenarios / hara_hazards /
    hara_studies / hara_mappings — but NOT hara_risk_assessments or machine_*.
    That gap is characterized (test_delete_does_not_cascade_assessments), not
    asserted as correct.
"""

from bson import ObjectId
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1"


# =============================================================================
# Helpers
# =============================================================================

async def _seed_project(db, name="proj") -> str:
    pid = ObjectId()
    await db.projects.insert_one({"_id": pid, "name": name})
    return str(pid)


async def _create_study(client, project_id, **body) -> dict:
    payload = {"name": "Study A", **body}
    resp = await client.post(f"{BASE}/projects/{project_id}/hara", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


# =============================================================================
# CREATE
# =============================================================================

async def test_create_returns_200_not_201(client, db):
    """POST create defines no status_code → FastAPI default is 200 for this route."""
    pid = await _seed_project(db)
    resp = await client.post(f"{BASE}/projects/{pid}/hara", json={"name": "S1"})
    assert resp.status_code == 200


async def test_create_defaults(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    assert body["projectId"] == pid
    assert body["name"] == "Study A"
    assert body["status"] == "draft"
    assert body["version"] == 1
    assert body["studyType"] == "iso26262"   # default
    assert body["id"]


async def test_create_persists_study_type_and_origin(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid, study_type="sotif", origin="requirements")
    doc = await db.hara_studies.find_one({"_id": ObjectId(body["id"])})
    assert doc["study_type"] == "sotif"
    assert doc["origin"] == "requirements"


async def test_create_origin_defaults_to_manual(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    doc = await db.hara_studies.find_one({"_id": ObjectId(body["id"])})
    assert doc["origin"] == "manual"


async def test_create_404_when_project_missing(client, db):
    missing = str(ObjectId())
    resp = await client.post(f"{BASE}/projects/{missing}/hara", json={"name": "S"})
    assert resp.status_code == 404


async def test_create_rejects_invalid_study_type(client, db):
    pid = await _seed_project(db)
    resp = await client.post(
        f"{BASE}/projects/{pid}/hara", json={"name": "S", "study_type": "iso9999"}
    )
    assert resp.status_code == 422


# =============================================================================
# LIST
# =============================================================================

async def test_list_returns_manual_studies(client, db):
    pid = await _seed_project(db)
    await _create_study(client, pid, name="A")
    await _create_study(client, pid, name="B")
    resp = await client.get(f"{BASE}/projects/{pid}/hara")
    assert resp.status_code == 200
    names = {s["name"] for s in resp.json()}
    assert names == {"A", "B"}


async def test_list_hides_non_manual_origin(client, db):
    """A study with origin='requirements' is excluded from the list."""
    pid = await _seed_project(db)
    await _create_study(client, pid, name="Manual")
    await _create_study(client, pid, name="FromReq", origin="requirements")
    resp = await client.get(f"{BASE}/projects/{pid}/hara")
    names = {s["name"] for s in resp.json()}
    assert names == {"Manual"}


async def test_list_includes_legacy_docs_without_origin(client, db):
    """Docs predating the origin field (origin absent) still appear."""
    pid = await _seed_project(db)
    now = "2026-01-01T00:00:00"
    await db.hara_studies.insert_one({
        "project_id": pid, "name": "Legacy", "status": "draft", "version": 1,
        "created_at": now, "updated_at": now,   # no `origin` key at all
    })
    resp = await client.get(f"{BASE}/projects/{pid}/hara")
    assert [s["name"] for s in resp.json()] == ["Legacy"]


async def test_list_404_when_project_missing(client, db):
    missing = str(ObjectId())
    resp = await client.get(f"{BASE}/projects/{missing}/hara")
    assert resp.status_code == 404


# =============================================================================
# GET
# =============================================================================

async def test_get_returns_study_with_null_vehicle_info(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    resp = await client.get(f"{BASE}/hara/{body['id']}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == body["id"]
    assert data["studyType"] == "iso26262"
    assert data["vehicleInfo"] is None          # none configured yet
    assert data["needsReverification"] is False


async def test_get_includes_vehicle_info_when_present(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    await db.hara_vehicle_info.insert_one({
        "hara_study_id": body["id"],
        "vehicle_type": "passenger_car",
        "automation_type": "driver_in_vehicle_non_autonomous",
        "max_speed": 180,
        "assumptions": [],
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    })
    resp = await client.get(f"{BASE}/hara/{body['id']}")
    vi = resp.json()["vehicleInfo"]
    assert vi is not None
    assert vi["vehicleType"] == "passenger_car"
    assert vi["maxSpeed"] == 180


async def test_get_404_when_missing(client, db):
    resp = await client.get(f"{BASE}/hara/{ObjectId()}")
    assert resp.status_code == 404


# =============================================================================
# UPDATE
# =============================================================================

async def test_update_name_and_status(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    resp = await client.patch(
        f"{BASE}/hara/{body['id']}", json={"name": "Renamed", "status": "in_progress"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Renamed"
    assert data["status"] == "in_progress"


async def test_update_rejects_bad_status(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    resp = await client.patch(f"{BASE}/hara/{body['id']}", json={"status": "bogus"})
    assert resp.status_code == 422


async def test_update_404_when_missing(client, db):
    resp = await client.patch(f"{BASE}/hara/{ObjectId()}", json={"name": "X"})
    assert resp.status_code == 404


# =============================================================================
# RENAME
# =============================================================================

async def test_rename(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    resp = await client.patch(f"{BASE}/hara/{body['id']}/rename", json={"name": "NewName"})
    assert resp.status_code == 200
    assert resp.json()["name"] == "NewName"
    doc = await db.hara_studies.find_one({"_id": ObjectId(body["id"])})
    assert doc["name"] == "NewName"


async def test_rename_404_when_missing(client, db):
    resp = await client.patch(f"{BASE}/hara/{ObjectId()}/rename", json={"name": "X"})
    assert resp.status_code == 404


# =============================================================================
# DELETE + cascade
# =============================================================================

async def test_delete_removes_study_and_cascades(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    sid = body["id"]

    # Seed cascade targets
    await db.hara_vehicle_info.insert_one({"hara_study_id": sid})
    await db.hara_operating_scenarios.insert_one({"hara_study_id": sid})
    await db.hara_hazards.insert_one({"hara_study_id": sid})
    await db.hara_mappings.insert_one({"hara_study_id": sid})

    resp = await client.delete(f"{BASE}/hara/{sid}")
    assert resp.status_code == 200
    assert resp.json()["success"] is True

    assert await db.hara_studies.find_one({"_id": ObjectId(sid)}) is None
    assert await db.hara_vehicle_info.find_one({"hara_study_id": sid}) is None
    assert await db.hara_operating_scenarios.find_one({"hara_study_id": sid}) is None
    assert await db.hara_hazards.find_one({"hara_study_id": sid}) is None
    assert await db.hara_mappings.find_one({"hara_study_id": sid}) is None


async def test_delete_does_not_cascade_assessments(client, db):
    """Characterization: delete does NOT clear hara_risk_assessments or the
    machine_* collections — orphan rows survive. Documented, not endorsed."""
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    sid = body["id"]
    await db.hara_risk_assessments.insert_one({"hara_study_id": sid})
    await db.hara_machine_info.insert_one({"hara_study_id": sid})

    await client.delete(f"{BASE}/hara/{sid}")

    assert await db.hara_risk_assessments.find_one({"hara_study_id": sid}) is not None
    assert await db.hara_machine_info.find_one({"hara_study_id": sid}) is not None


async def test_delete_404_when_missing(client, db):
    resp = await client.delete(f"{BASE}/hara/{ObjectId()}")
    assert resp.status_code == 404


# =============================================================================
# VERIFY-RESULT state
# =============================================================================

async def test_save_and_get_verify_result(client, db):
    pid = await _seed_project(db)
    body = await _create_study(client, pid)
    sid = body["id"]

    save = await client.patch(
        f"{BASE}/hara/{sid}/verify-result",
        json={"stages": [{"stage": 1}], "total_fixes": 3, "requested_by": "u@x.com"},
    )
    assert save.status_code == 200
    assert save.json()["success"] is True

    got = await client.get(f"{BASE}/hara/{sid}/verify-result")
    assert got.status_code == 200
    data = got.json()
    assert data["lastVerifyResult"]["total_fixes"] == 3
    assert data["lastVerifiedBy"] == "u@x.com"
    assert data["needsReverification"] is False


async def test_save_verify_result_404_when_missing(client, db):
    resp = await client.patch(
        f"{BASE}/hara/{ObjectId()}/verify-result",
        json={"stages": [], "total_fixes": 0, "requested_by": "u"},
    )
    assert resp.status_code == 404


async def test_get_verify_result_404_when_missing(client, db):
    resp = await client.get(f"{BASE}/hara/{ObjectId()}/verify-result")
    assert resp.status_code == 404