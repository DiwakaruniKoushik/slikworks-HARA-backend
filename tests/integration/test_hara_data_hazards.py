# tests/integration/test_hara_data_hazards.py
"""
Integration tests for the hazards half of app/api/v1/hara_data.py
(mounted at /api/v1/hara): HAZOP import, the available-from-hazop picker, and
hazard read / update / delete with cascade.

HAZOP-import reads four collections; the seed helper builds a consistent graph:
  hazop_functions   { _id, hazop_study_id, name }
  hazop_guidewords  { _id, hazop_study_id, name }
  hazop_hazards     { _id, hazop_study_id, hazard_id, name, description, severity }
  hazard_mappings   { hazop_study_id, function_id, guideword_id, hazard_ids: [...] }
where hazard_mappings.function_id/guideword_id == str(_id) of the function/guideword
docs, and hazard_mappings.hazard_ids entries == hazop_hazards.hazard_id values.

Pinned against source:
  * import assigns HARA-scoped sequential ids H001, H002, … =
    f"H{existing_count + inserted + 1:03d}", independent of the HAZOP hazard_id.
  * the original HAZOP _id is stored as source_hazard_object_id (traceability +
    dedup key). Re-importing the same hazard is skipped, not duplicated.
  * req.hazard_ids filters to a subset; empty/None imports all mapped hazards.
  * 404 if no hazard_mappings exist for the hazop study; 404 if none of the
    requested ids appear; 400 if URL sid != body hara_study_id.
  * delete_hazard cascade uses TWO keys (this is Q2, confirmed intentional):
    mappings.delete_by_hazard(sid, hazard_object_id)  — Mongo _id
    RA.delete_by_hazard(sid, doc.hazard_id)           — user-facing "H001"

Request bodies use snake_case keys: populate_by_name accepts the field names, and
the camelCase aliases on list fields are among those pydantic reports as ignored
(UnsupportedFieldAttributeWarning), so snake_case is the guaranteed-binding form.
"""

from datetime import datetime

from bson import ObjectId
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/hara"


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


async def _seed_hazop_graph(db, hazop_study_id="HZ1", hazard_specs=None):
    """Build a minimal consistent HAZOP graph: one function, one guideword, and
    one hazard per spec, all wired through a single hazard_mappings doc.

    hazard_specs: list of (hazard_id, name). Defaults to one hazard.
    Returns {hazard_id: source_hazard_object_id(str)} for assertions.
    """
    if hazard_specs is None:
        hazard_specs = [("HZH-1", "Unintended acceleration")]

    fn_id = ObjectId()
    gw_id = ObjectId()
    await db.hazop_functions.insert_one(
        {"_id": fn_id, "hazop_study_id": hazop_study_id, "name": "Propulsion control"}
    )
    await db.hazop_guidewords.insert_one(
        {"_id": gw_id, "hazop_study_id": hazop_study_id, "name": "More"}
    )

    src_ids = {}
    hazard_ids = []
    for hz_id, name in hazard_specs:
        oid = ObjectId()
        await db.hazop_hazards.insert_one({
            "_id": oid, "hazop_study_id": hazop_study_id, "hazard_id": hz_id,
            "name": name, "description": f"{name} description", "severity": "High",
        })
        src_ids[hz_id] = str(oid)
        hazard_ids.append(hz_id)

    await db.hazard_mappings.insert_one({
        "hazop_study_id": hazop_study_id,
        "function_id": str(fn_id),
        "guideword_id": str(gw_id),
        "hazard_ids": hazard_ids,
    })
    return src_ids


async def _seed_hazard(db, sid, *, hazard_id="H001", name="Seeded hazard") -> str:
    """Insert a hara_hazards doc directly; returns its Mongo _id string."""
    oid = ObjectId()
    await db.hara_hazards.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "hazard_id": hazard_id, "name": name, "description": "desc",
        "severity": "High", "upload_method": "manual", "uploaded_by": "u",
        "source_hazop_study_id": None, "source_hazard_object_id": None,
        "is_synced": False, "function_guideword_links": [],
        "created_at": datetime.utcnow(), "updated_at": datetime.utcnow(),
    })
    return str(oid)


def _import_body(sid, *, hazop="HZ1", hazard_ids=None):
    body = {
        "project_id": "P1", "uploaded_by": "u@x.com",
        "hara_study_id": sid, "source_hazop_study_id": hazop,
    }
    if hazard_ids is not None:
        body["hazard_ids"] = hazard_ids
    return body


# =============================================================================
# HAZOP IMPORT
# =============================================================================

async def test_import_all_mapped_hazards(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel"), ("HZH-2", "Brake fail")])
    resp = await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid))
    assert resp.status_code == 201
    data = resp.json()
    assert data["dataType"] == "hazards"
    assert data["count"] == 2
    # HARA-scoped sequential ids assigned, independent of HAZOP ids
    hara_ids = {i["hazardId"] for i in data["items"]}
    assert hara_ids == {"H001", "H002"}


async def test_import_preserves_source_object_id(client, db):
    sid = await _seed_study(db)
    src = await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel")])
    await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid))
    doc = await db.hara_hazards.find_one({"hara_study_id": sid})
    assert doc["source_hazard_object_id"] == src["HZH-1"]
    assert doc["source_hazop_study_id"] == "HZ1"
    assert doc["hazard_id"] == "H001"
    assert doc["upload_method"] == "hazop_import"


async def test_import_resolves_fgw_link_names(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel")])
    await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid))
    doc = await db.hara_hazards.find_one({"hara_study_id": sid})
    links = doc["function_guideword_links"]
    assert len(links) == 1
    assert links[0]["function_name"] == "Propulsion control"
    assert links[0]["guideword_name"] == "More"


async def test_import_subset_by_hazard_ids(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel"), ("HZH-2", "Brake")])
    resp = await client.post(
        f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid, hazard_ids=["HZH-2"])
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 1
    docs = await db.hara_hazards.find({"hara_study_id": sid}).to_list(None)
    assert len(docs) == 1
    assert docs[0]["name"] == "Brake"


async def test_reimport_skips_duplicates(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel")])
    first = await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid))
    assert first.json()["count"] == 1
    second = await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid))
    assert second.status_code == 201
    assert second.json()["count"] == 0   # already imported → skipped
    total = await db.hara_hazards.count_documents({"hara_study_id": sid})
    assert total == 1


async def test_import_sequential_ids_continue_across_imports(client, db):
    """Second import continues the H-sequence from the existing count."""
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "A")])
    await _seed_hazop_graph(db, "HZ2", [("HZH-9", "B")])
    await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid, hazop="HZ1"))
    await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid, hazop="HZ2"))
    ids = {d["hazard_id"] for d in await db.hara_hazards.find({"hara_study_id": sid}).to_list(None)}
    assert ids == {"H001", "H002"}


async def test_import_404_when_no_mappings(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid, hazop="NOPE")
    )
    assert resp.status_code == 404


async def test_import_404_when_requested_ids_absent(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel")])
    resp = await client.post(
        f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid, hazard_ids=["NOT-THERE"])
    )
    assert resp.status_code == 404


async def test_import_400_when_url_body_mismatch(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel")])
    other = str(ObjectId())
    body = _import_body(other)   # body hara_study_id != URL sid
    resp = await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=body)
    assert resp.status_code == 400


# =============================================================================
# AVAILABLE-FROM-HAZOP PICKER
# =============================================================================

async def test_available_lists_unimported_hazards(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel"), ("HZH-2", "Brake")])
    resp = await client.get(f"{BASE}/{sid}/hazards/available-from-hazop/HZ1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    names = {h["name"] for h in data["hazards"]}
    assert names == {"Accel", "Brake"}


async def test_available_excludes_already_imported(client, db):
    sid = await _seed_study(db)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel"), ("HZH-2", "Brake")])
    # Import only HZH-1, then the picker should list only HZH-2.
    await client.post(
        f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid, hazard_ids=["HZH-1"])
    )
    resp = await client.get(f"{BASE}/{sid}/hazards/available-from-hazop/HZ1")
    data = resp.json()
    assert data["total"] == 1
    assert data["hazards"][0]["name"] == "Brake"


async def test_available_empty_when_no_mappings(client, db):
    sid = await _seed_study(db)
    resp = await client.get(f"{BASE}/{sid}/hazards/available-from-hazop/NONE")
    assert resp.status_code == 200
    assert resp.json() == {"hazards": [], "total": 0}


# =============================================================================
# READ / UPDATE
# =============================================================================

async def test_get_hazards(client, db):
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", name="First")
    await _seed_hazard(db, sid, hazard_id="H002", name="Second")
    resp = await client.get(f"{BASE}/{sid}/hazards")
    assert resp.status_code == 200
    names = {h["name"] for h in resp.json()}
    assert names == {"First", "Second"}


async def test_update_hazard(client, db):
    sid = await _seed_study(db)
    oid = await _seed_hazard(db, sid, name="Original")
    resp = await client.patch(
        f"{BASE}/{sid}/hazards/{oid}", json={"name": "Renamed", "severity": "Low"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "Renamed"
    assert data["severity"] == "Low"


async def test_update_hazard_404(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(f"{BASE}/{sid}/hazards/{ObjectId()}", json={"name": "X"})
    assert resp.status_code == 404


# =============================================================================
# DELETE + cascade (Q2: two-key cascade)
# =============================================================================

async def test_delete_hazard(client, db):
    sid = await _seed_study(db)
    oid = await _seed_hazard(db, sid, hazard_id="H001")
    resp = await client.delete(f"{BASE}/{sid}/hazards/{oid}")
    assert resp.status_code == 200
    assert resp.json()["success"] is True
    assert await db.hara_hazards.find_one({"_id": ObjectId(oid)}) is None


async def test_delete_hazard_404(client, db):
    sid = await _seed_study(db)
    resp = await client.delete(f"{BASE}/{sid}/hazards/{ObjectId()}")
    assert resp.status_code == 404


async def test_delete_hazard_cascade_uses_two_keys(client, db):
    """Q2 confirmed: mappings are keyed on the hazard's Mongo _id, but risk
    assessments are keyed on the user-facing hazard_id ("H001"). delete_hazard
    passes the right key to each cascade — so both are removed."""
    sid = await _seed_study(db)
    oid = await _seed_hazard(db, sid, hazard_id="H001")

    # A mapping row keyed on the Mongo _id:
    await db.hara_mappings.insert_one({"hara_study_id": sid, "hazard_id": oid})
    # A risk assessment keyed on the USER-FACING hazard_id:
    await db.hara_risk_assessments.insert_one({"hara_study_id": sid, "hazard_id": "H001"})

    await client.delete(f"{BASE}/{sid}/hazards/{oid}")

    assert await db.hara_mappings.find_one({"hazard_id": oid}) is None
    assert await db.hara_risk_assessments.find_one({"hazard_id": "H001"}) is None


# =============================================================================
# invalidate seam
# =============================================================================

async def test_import_flags_verified_study(client, db):
    sid = await _seed_study(db, verified=True)
    await _seed_hazop_graph(db, "HZ1", [("HZH-1", "Accel")])
    await client.post(f"{BASE}/{sid}/hazards/from-hazop", json=_import_body(sid))
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc["needs_reverification"] is True
    
    
# =============================================================================
# COVERAGE-LIFT — HaraDataService hazard arms (hazop import, update/delete)
# =============================================================================

import pytest as _pytest
from bson import ObjectId as _OID
from fastapi import HTTPException as _HTTPExc

from app.services.hara_data_service import HaraDataService
from app.models.hara_data import HazopImportRequest, HaraHazardUpdate


async def _mk_study_h(db) -> str:
    sid = _OID()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": "iso26262",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


async def _seed_hazop(db, hazop_sid, *, hazard_ids=("HZ1",)):
    """Seed a minimal HAZOP study: one function, one guideword, a mapping linking
    them to the hazard ids, and a hazop_hazards doc per id."""
    f = _OID()
    g = _OID()
    await db.hazop_functions.insert_one({
        "_id": f, "hazop_study_id": hazop_sid, "name": "Steering", "function_id": "F1"})
    await db.hazop_guidewords.insert_one({
        "_id": g, "hazop_study_id": hazop_sid, "name": "Loss of", "guideword_id": "G1"})
    await db.hazard_mappings.insert_one({
        "hazop_study_id": hazop_sid, "function_id": str(f), "guideword_id": str(g),
        "hazard_ids": list(hazard_ids)})
    docs = []
    for hid in hazard_ids:
        docs.append({
            "_id": _OID(), "hazop_study_id": hazop_sid, "hazard_id": hid,
            "name": f"Hazard {hid}", "description": f"{hid} desc", "severity": "High"})
    if docs:
        await db.hazop_hazards.insert_many(docs)
    return str(f), str(g)


def _import_req(hara_sid, hazop_sid, **over):
    base = dict(projectId="P1", haraStudyId=hara_sid,
                sourceHazopStudyId=hazop_sid, uploadedBy="u")
    base.update(over)
    return HazopImportRequest(**base)


# ── import_hazards_from_hazop ─────────────────────────────────────────────────

async def test_import_hazop_404_no_mappings(db):
    sid = await _mk_study_h(db)
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.import_hazards_from_hazop(_import_req(sid, "empty-hazop"))
    assert exc.value.status_code == 404


async def test_import_hazop_404_none_requested_match(db):
    sid = await _mk_study_h(db)
    hazop_sid = "HZP-1"
    await _seed_hazop(db, hazop_sid, hazard_ids=("HZ1",))
    svc = HaraDataService(db)
    # Filter to a hazard id that isn't in the mappings.
    with _pytest.raises(_HTTPExc) as exc:
        await svc.import_hazards_from_hazop(
            _import_req(sid, hazop_sid, hazardIds=["NOPE"]))
    assert exc.value.status_code == 404


async def test_import_hazop_happy_sequential_ids(db):
    sid = await _mk_study_h(db)
    hazop_sid = "HZP-2"
    await _seed_hazop(db, hazop_sid, hazard_ids=("HZ1", "HZ2"))
    svc = HaraDataService(db)
    resp = await svc.import_hazards_from_hazop(_import_req(sid, hazop_sid))
    assert resp.count == 2
    hara_ids = {i["hazardId"] for i in resp.items}
    assert hara_ids == {"H001", "H002"}     # HARA-scoped sequential, not HAZOP ids
    # Persisted with source traceability + resolved F×GW link names.
    docs = await db.hara_hazards.find({"hara_study_id": sid}).to_list(None)
    assert all(d["source_hazop_study_id"] == hazop_sid for d in docs)
    assert all(d["function_guideword_links"][0]["function_name"] == "Steering" for d in docs)


async def test_import_hazop_skips_duplicates(db):
    sid = await _mk_study_h(db)
    hazop_sid = "HZP-3"
    await _seed_hazop(db, hazop_sid, hazard_ids=("HZ1",))
    svc = HaraDataService(db)
    first = await svc.import_hazards_from_hazop(_import_req(sid, hazop_sid))
    assert first.count == 1
    # Re-import the same hazard → skipped by source_hazard_object_id.
    second = await svc.import_hazards_from_hazop(_import_req(sid, hazop_sid))
    assert second.count == 0
    assert "Skipped" in second.message
    assert await db.hara_hazards.count_documents({"hara_study_id": sid}) == 1


# ── update / delete hazard ────────────────────────────────────────────────────

async def test_update_hazard_404(db):
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.update_hazard(str(_OID()), HaraHazardUpdate(name="new"))
    assert exc.value.status_code == 404


async def test_update_hazard_happy(db):
    sid = await _mk_study_h(db)
    hazop_sid = "HZP-4"
    await _seed_hazop(db, hazop_sid, hazard_ids=("HZ1",))
    svc = HaraDataService(db)
    resp = await svc.import_hazards_from_hazop(_import_req(sid, hazop_sid))
    oid = resp.items[0]["id"]
    updated = await svc.update_hazard(oid, HaraHazardUpdate(description="revised"))
    assert updated.description == "revised"


async def test_delete_hazard_404(db):
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.delete_hazard(str(_OID()), "some-study")
    assert exc.value.status_code == 404


async def test_delete_hazard_cascades(db):
    sid = await _mk_study_h(db)
    hazop_sid = "HZP-5"
    await _seed_hazop(db, hazop_sid, hazard_ids=("HZ1",))
    svc = HaraDataService(db)
    resp = await svc.import_hazards_from_hazop(_import_req(sid, hazop_sid))
    oid = resp.items[0]["id"]
    hara_hazard_id = resp.items[0]["hazardId"]   # H001
    # Seed an RA tied to this hazard's user-facing id so the cascade has something to remove.
    await db.hara_risk_assessments.insert_one({
        "_id": _OID(), "hara_study_id": sid, "hazard_id": hara_hazard_id,
        "scenario_id": "s1", "not_applicable": False, "is_generated": False,
        "comments": [], "change_log": []})
    out = await svc.delete_hazard(oid, sid)
    assert out["success"] is True
    assert await db.hara_hazards.count_documents({"hara_study_id": sid}) == 0
    assert await db.hara_risk_assessments.count_documents(
        {"hara_study_id": sid, "hazard_id": hara_hazard_id}) == 0
    
# =============================================================================
# COVERAGE-LIFT — HaraHazardRepository direct methods
# =============================================================================

from app.repos.hara_data_repo import HaraHazardRepository as _HazRepo


def _haz_doc(sid, *, hid="H001", src_hazop=None, src_obj=None):
    return {
        "project_id": "P1", "hara_study_id": sid, "hazard_id": hid,
        "name": f"Hazard {hid}", "description": "d", "severity": "High",
        "upload_method": "manual", "uploaded_by": "u",
        "source_hazop_study_id": src_hazop,
        "source_hazard_object_id": src_obj,
        "is_synced": True, "function_guideword_links": [],
    }


async def test_haz_repo_get_by_hazard_id_found_and_none(db):
    sid = await _mk_study_h(db)
    repo = _HazRepo(db)
    await repo.create(_haz_doc(sid, hid="H042"))
    found = await repo.get_by_hazard_id(sid, "H042")
    assert found is not None
    assert found.hazard_id == "H042"
    assert await repo.get_by_hazard_id(sid, "H999") is None


async def test_haz_repo_get_by_source_hazop(db):
    sid = await _mk_study_h(db)
    repo = _HazRepo(db)
    await repo.create(_haz_doc(sid, hid="H001", src_hazop="HZP-A"))
    await repo.create(_haz_doc(sid, hid="H002", src_hazop="HZP-A"))
    await repo.create(_haz_doc(sid, hid="H003", src_hazop="HZP-B"))
    rows = await repo.get_by_source_hazop(sid, "HZP-A")
    assert {r.hazard_id for r in rows} == {"H001", "H002"}


async def test_haz_repo_get_by_source_object_id_none_arm(db):
    sid = await _mk_study_h(db)
    repo = _HazRepo(db)
    assert await repo.get_by_source_hazard_object_id(sid, "no-such-obj") is None


async def test_haz_repo_create_single(db):
    sid = await _mk_study_h(db)
    repo = _HazRepo(db)
    created = await repo.create(_haz_doc(sid, hid="H100"))
    assert created.id is not None
    assert created.hazard_id == "H100"


async def test_haz_repo_mark_out_of_sync(db):
    sid = await _mk_study_h(db)
    repo = _HazRepo(db)
    await repo.create(_haz_doc(sid, hid="H001", src_obj="SRC-1"))
    await repo.mark_out_of_sync(sid, "SRC-1")
    doc = await db.hara_hazards.find_one({"hara_study_id": sid, "hazard_id": "H001"})
    assert doc["is_synced"] is False


async def test_haz_repo_delete_by_study(db):
    sid = await _mk_study_h(db)
    repo = _HazRepo(db)
    await repo.create(_haz_doc(sid, hid="H001"))
    await repo.create(_haz_doc(sid, hid="H002"))
    n = await repo.delete_by_study(sid)
    assert n == 2
    assert await repo.get_by_study(sid) == []