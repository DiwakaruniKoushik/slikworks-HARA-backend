# tests/integration/test_vehicle_info.py
"""
Integration tests for app/api/v1/vehicle_info.py (prefix /api/v1/vehicle-info).
No LLM. Exercises the service→repo→Mongo upsert path, assumption sub-array CRUD
with AS-NNN sequence generation, the banner-dismiss endpoint, and the
invalidate_verification seam on BOTH sides of its guard.

BUG-vehicle-info-1 (confirmed in source, deferred): the assumption endpoints
(add/update/delete) 500 when they are the FIRST write to hara_vehicle_info for a
study. Root cause: add_assumption's find_one_and_update upserts with NO
$setOnInsert created_at (unlike VehicleInfoRepository.upsert, which seeds it), so
the freshly-inserted doc has created_at=None — and VehicleInfoResponse.created_at
is a required datetime → ValidationError (500 to the client under uvicorn; surfaces
as a raised exception under ASGITransport). In practice the frontend always
configures vehicle info (calling upsert, which seeds created_at) before adding
assumptions, so the happy-path tests below deliberately upsert first — that is
the real user flow. The broken first-write path is pinned as xfail(strict=True)
plus a companion characterization.

Pinned against source:
  * upsert $set only fields the client sent; steering_capability writes dotted
    subfields; $setOnInsert seeds assumptions:[] + created_at.
  * add_assumption assigns AS-001, AS-002, … via _get_next_assumption_sequence.
  * update_assumption 404s on a missing assumption_id; delete_assumption does
    NOT (it $pulls and returns the doc regardless) — characterized below.
  * invalidate_verification flips needs_reverification=True ONLY when the study
    already has last_verified_at; a never-verified study is left untouched.
  * project_id / updated_by are required query params (missing → 422).
"""

from bson import ObjectId
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/vehicle-info"
Q = "project_id=P1&updated_by=u@x.com"


# =============================================================================
# Helpers
# =============================================================================

async def _seed_study(db, *, verified=False) -> str:
    sid = ObjectId()
    doc = {
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": "iso26262",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    }
    if verified:
        doc["last_verified_at"] = "2026-01-02T00:00:00"
        doc["needs_reverification"] = False
    await db.hara_studies.insert_one(doc)
    return str(sid)


async def _upsert_vehicle_info(client, sid, **fields):
    """Configure vehicle info first — this seeds created_at via $setOnInsert, so
    subsequent assumption calls don't hit BUG-vehicle-info-1. Mirrors the real
    frontend flow (vehicle info is set before assumptions are added)."""
    body = fields or {"vehicle_type": "passenger_car"}
    resp = await client.patch(f"{BASE}/{sid}?{Q}", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


# =============================================================================
# UPSERT / GET
# =============================================================================

async def test_get_absent_returns_null(client, db):
    sid = await _seed_study(db)
    resp = await client.get(f"{BASE}/{sid}")
    assert resp.status_code == 200
    assert resp.json() is None


async def test_upsert_creates_then_get_returns_it(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(
        f"{BASE}/{sid}?{Q}",
        json={"vehicle_type": "passenger_car", "max_speed": 180},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["vehicleType"] == "passenger_car"
    assert data["maxSpeed"] == 180
    assert data["assumptions"] == []

    got = await client.get(f"{BASE}/{sid}")
    assert got.json()["vehicleType"] == "passenger_car"


async def test_upsert_only_sets_provided_fields(client, db):
    sid = await _seed_study(db)
    await client.patch(f"{BASE}/{sid}?{Q}", json={"vehicle_type": "motorcycle", "max_speed": 100})
    await client.patch(f"{BASE}/{sid}?{Q}", json={"max_speed": 120})
    doc = await db.hara_vehicle_info.find_one({"hara_study_id": sid})
    assert doc["vehicle_type"] == "motorcycle"
    assert doc["max_speed"] == 120


async def test_upsert_steering_capability_dotted_subfields(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(
        f"{BASE}/{sid}?{Q}",
        json={"steering_capability": {"velocity_ms": 10, "steering_angle_deg": 40}},
    )
    assert resp.status_code == 200
    doc = await db.hara_vehicle_info.find_one({"hara_study_id": sid})
    assert doc["steering_capability"]["velocity_ms"] == 10
    assert doc["steering_capability"]["steering_angle_deg"] == 40


async def test_upsert_rejects_bad_vehicle_type(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(f"{BASE}/{sid}?{Q}", json={"vehicle_type": "spaceship"})
    assert resp.status_code == 422


async def test_upsert_rejects_negative_speed(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(f"{BASE}/{sid}?{Q}", json={"max_speed": -5})
    assert resp.status_code == 422


async def test_upsert_accepts_legacy_automation_alias(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(
        f"{BASE}/{sid}?{Q}", json={"automation_type": "driver_in_car_autonomous"}
    )
    assert resp.status_code == 200


async def test_upsert_missing_required_query_param_422(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(f"{BASE}/{sid}?project_id=P1", json={"max_speed": 100})
    assert resp.status_code == 422


# =============================================================================
# ASSUMPTIONS — CRUD + AS-NNN sequence
# (upsert-first: the real frontend flow, avoids BUG-vehicle-info-1)
# =============================================================================

async def test_add_assumption_sequence(client, db):
    sid = await _seed_study(db)
    await _upsert_vehicle_info(client, sid)   # seed created_at first
    r1 = await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "first"})
    assert r1.status_code == 201
    r2 = await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "second"})
    assert r2.status_code == 201

    ids = [a["assumptionId"] for a in r2.json()["assumptions"]]
    assert ids == ["AS-001", "AS-002"]
    descs = [a["description"] for a in r2.json()["assumptions"]]
    assert descs == ["first", "second"]


async def test_add_assumption_rejects_empty_description(client, db):
    sid = await _seed_study(db)
    await _upsert_vehicle_info(client, sid)
    resp = await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": ""})
    assert resp.status_code == 422


async def test_update_assumption(client, db):
    sid = await _seed_study(db)
    await _upsert_vehicle_info(client, sid)
    await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "orig"})
    resp = await client.patch(
        f"{BASE}/{sid}/assumptions/AS-001?{Q}", json={"description": "edited"}
    )
    assert resp.status_code == 200
    a = resp.json()["assumptions"][0]
    assert a["assumptionId"] == "AS-001"
    assert a["description"] == "edited"


async def test_update_assumption_404_when_missing(client, db):
    sid = await _seed_study(db)
    await _upsert_vehicle_info(client, sid)
    await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "orig"})
    resp = await client.patch(
        f"{BASE}/{sid}/assumptions/AS-999?{Q}", json={"description": "x"}
    )
    assert resp.status_code == 404


async def test_delete_assumption(client, db):
    sid = await _seed_study(db)
    await _upsert_vehicle_info(client, sid)
    await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "a"})
    await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "b"})
    resp = await client.delete(f"{BASE}/{sid}/assumptions/AS-001?{Q}")
    assert resp.status_code == 200
    remaining = [a["assumptionId"] for a in resp.json()["assumptions"]]
    assert remaining == ["AS-002"]


async def test_delete_nonexistent_assumption_current_behavior(client, db):
    """Characterization: deleting an assumption_id that isn't present still
    returns 200 with the unchanged list — the repo $pulls and returns the doc
    regardless, so there is no 404 on this path."""
    sid = await _seed_study(db)
    await _upsert_vehicle_info(client, sid)
    await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "a"})
    resp = await client.delete(f"{BASE}/{sid}/assumptions/AS-999?{Q}")
    assert resp.status_code == 200
    assert [a["assumptionId"] for a in resp.json()["assumptions"]] == ["AS-001"]


# =============================================================================
# BUG-vehicle-info-1 — assumption-first (no prior upsert) 500s
# =============================================================================

async def test_add_assumption_first_write_raises_current_behavior(client, db):
    """Companion characterization for BUG-vehicle-info-1: adding an assumption as
    the FIRST write to hara_vehicle_info (no prior upsert) fails while building
    the response model — the upserted doc has created_at=None and
    VehicleInfoResponse.created_at is a required datetime. Under ASGITransport
    this surfaces as a raised ValidationError (uvicorn would turn it into a 500
    for the client)."""
    from pydantic import ValidationError

    sid = await _seed_study(db)
    with pytest.raises(ValidationError):
        await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "a"})


@pytest.mark.xfail(
    strict=True,
    reason="BUG-vehicle-info-1: add_assumption upsert lacks $setOnInsert created_at; "
           "first-write path 500s. Should 201.",
)
async def test_add_assumption_first_write_should_succeed(client, db):
    """Intended contract: adding an assumption should work even when it's the
    first write to hara_vehicle_info (created_at should be seeded on insert)."""
    sid = await _seed_study(db)
    resp = await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "a"})
    assert resp.status_code == 201


# =============================================================================
# invalidate_verification seam — BOTH sides of the guard
# =============================================================================

async def test_mutation_does_not_flag_never_verified_study(client, db):
    sid = await _seed_study(db, verified=False)
    await client.patch(f"{BASE}/{sid}?{Q}", json={"max_speed": 100})
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc.get("needs_reverification") in (None, False)


async def test_mutation_flags_already_verified_study(client, db):
    sid = await _seed_study(db, verified=True)
    await client.patch(f"{BASE}/{sid}?{Q}", json={"max_speed": 100})
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc["needs_reverification"] is True


async def test_add_assumption_flags_verified_study(client, db):
    sid = await _seed_study(db, verified=True)
    await _upsert_vehicle_info(client, sid)     # seed created_at (avoid bug #1)
    await client.post(f"{BASE}/{sid}/assumptions?{Q}", json={"description": "a"})
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc["needs_reverification"] is True


# =============================================================================
# BANNER DISMISS
# =============================================================================

async def test_banner_dismiss(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/banner-dismiss",
        json={"project_id": "P1", "dismissed_by": "u@x.com", "banner_type": "mapping"},
    )
    assert resp.status_code == 200
    assert resp.json()["success"] is True
    
    
# =============================================================================
# COVERAGE-LIFT — VehicleInfoService assumption CRUD + delete_by_study_id bug
# =============================================================================

import pytest as _pytest
from fastapi import HTTPException as _HTTPExc

from app.services.vehicle_info_service import VehicleInfoService
from app.models.vehicle_info import (
    VehicleInfoUpdate as _VInfoUpdate,
    AssumptionCreate as _AsmCreate,
    AssumptionUpdate as _AsmUpdate,
)

_VI_SID = "vi-study-1"


async def _seed_vinfo_doc(svc, sid=_VI_SID):
    """Seed via upsert so the doc gets created_at ($setOnInsert) — this is the
    prerequisite for add_assumption to succeed (add_assumption itself does NOT
    set created_at on insert; see BUG-vehicle-info-1)."""
    return await svc.upsert(sid, _VInfoUpdate(vehicle_type="passenger_car"), updated_by="u")


# ── upsert + get ──────────────────────────────────────────────────────────────

async def test_vinfo_upsert_creates_and_maps_camelcase(db):
    svc = VehicleInfoService(db)
    resp = await _seed_vinfo_doc(svc)
    assert resp.vehicle_type == "passenger_car"
    assert resp.hara_study_id == _VI_SID
    # by_alias serialization
    assert resp.model_dump(by_alias=True)["haraStudyId"] == _VI_SID


async def test_vinfo_get_none_when_absent(db):
    svc = VehicleInfoService(db)
    assert await svc.get_by_study_id("no-such-study") is None


async def test_vinfo_get_after_upsert(db):
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    got = await svc.get_by_study_id(_VI_SID)
    assert got is not None
    assert got.vehicle_type == "passenger_car"


# ── add / update / delete assumption (happy) ───────────────────────────────────

async def test_add_assumption_sequential_ids(db):
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    r1 = await svc.add_assumption(_VI_SID, _AsmCreate(description="Speed limited"))
    assert any(a.assumption_id == "AS-001" for a in r1.assumptions)
    r2 = await svc.add_assumption(_VI_SID, _AsmCreate(description="Highway only"))
    ids = {a.assumption_id for a in r2.assumptions}
    assert ids == {"AS-001", "AS-002"}


async def test_update_assumption_happy(db):
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    await svc.add_assumption(_VI_SID, _AsmCreate(description="original"))
    updated = await svc.update_assumption(_VI_SID, "AS-001", _AsmUpdate(description="edited"))
    asm = next(a for a in updated.assumptions if a.assumption_id == "AS-001")
    assert asm.description == "edited"


async def test_update_assumption_404(db):
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.update_assumption(_VI_SID, "AS-999", _AsmUpdate(description="x"))
    assert exc.value.status_code == 404


async def test_delete_assumption_happy(db):
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    await svc.add_assumption(_VI_SID, _AsmCreate(description="to remove"))
    resp = await svc.delete_assumption(_VI_SID, "AS-001")
    assert all(a.assumption_id != "AS-001" for a in resp.assumptions)


async def test_delete_assumption_missing_id_is_noop(db):
    """delete_assumption's $pull matches on the STUDY, not the assumption id, so
    removing a nonexistent id finds the doc, pulls nothing, and returns 200 with
    the list unchanged — it does NOT 404 (unlike update_assumption, which matches
    on the id and 404s). Asymmetry is intentional-by-omission, pinned here."""
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    await svc.add_assumption(_VI_SID, _AsmCreate(description="keep me"))
    resp = await svc.delete_assumption(_VI_SID, "AS-999")   # nonexistent
    assert resp.assumptions[0].assumption_id == "AS-001"    # untouched, no 404


# ── _get_next_assumption_sequence (via repo) ────────────────────────────────────

async def test_assumption_sequence_helper(db):
    from app.repos.vehicle_info_repo import VehicleInfoRepository
    repo = VehicleInfoRepository(db)
    # empty study → 1
    assert await repo._get_next_assumption_sequence("empty-seq") == 1
    # seed a doc with mixed valid + junk assumption ids
    await db.hara_vehicle_info.insert_one({
        "hara_study_id": "seq-study",
        "assumptions": [
            {"assumption_id": "AS-001", "description": "a"},
            {"assumption_id": "AS-003", "description": "b"},
            {"assumption_id": "junk",   "description": "c"},   # skipped
        ],
    })
    assert await repo._get_next_assumption_sequence("seq-study") == 4   # max(1,3)+1


# ── delete_by_study_id — CONFIRMED BUG ──────────────────────────────────────────

async def test_delete_by_study_id_raises_typeerror(db):
    """Companion characterization: vehicle_info_repo.delete_by_study_id treats the
    pymongo DeleteResult as a dict (`'assumptions' not in result`, `result[...]=`,
    `VehicleInfoInDB(**result)`) → raises TypeError. Declared -> bool, never
    returns one."""
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    with _pytest.raises(TypeError):
        await svc.delete_by_study_id(_VI_SID)


@_pytest.mark.xfail(
    strict=True,
    reason="vehicle_info_repo.delete_by_study_id mishandles the pymongo DeleteResult "
           "(treats it as a dict and unpacks it into VehicleInfoInDB) — raises "
           "TypeError instead of returning a bool.",
)
async def test_delete_by_study_id_should_return_bool(db):
    """Intended contract: deleting an existing vehicle_info returns True."""
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    result = await svc.delete_by_study_id(_VI_SID)
    assert result is True
    
# =============================================================================
# COVERAGE-LIFT — VehicleInfoService repo-failure error arms (500 / 404)
# =============================================================================

async def test_upsert_500_when_repo_fails(db, monkeypatch):
    """repo.upsert returning falsy → service raises HTTPException 500."""
    svc = VehicleInfoService(db)
    async def _fail(*a, **k):
        return None
    monkeypatch.setattr(svc.repo, "upsert", _fail)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.upsert(_VI_SID, _VInfoUpdate(vehicle_type="passenger_car"))
    assert exc.value.status_code == 500


async def test_add_assumption_500_when_repo_fails(db, monkeypatch):
    """repo.add_assumption returning falsy → service raises HTTPException 500."""
    svc = VehicleInfoService(db)
    await _seed_vinfo_doc(svc)
    async def _fail(*a, **k):
        return None
    monkeypatch.setattr(svc.repo, "add_assumption", _fail)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.add_assumption(_VI_SID, _AsmCreate(description="x"))
    assert exc.value.status_code == 500


async def test_delete_assumption_404_on_absent_study(db):
    """delete_assumption on a study with NO vehicle_info doc → repo's
    find_one_and_update matches nothing → None → service raises 404. (Distinct
    from the missing-id-on-existing-doc no-op: there the doc IS found and $pull
    returns it unchanged.)"""
    svc = VehicleInfoService(db)
    # No _seed_vinfo_doc — the study has no hara_vehicle_info document at all.
    with _pytest.raises(_HTTPExc) as exc:
        await svc.delete_assumption("no-vinfo-study", "AS-001")
    assert exc.value.status_code == 404