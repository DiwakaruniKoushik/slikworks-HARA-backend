# tests/integration/test_hara_mapping.py
"""
Integration tests for app/api/v1/hara_mapping.py (mounted at /api/v1/hara) — the
hazard↔operating-scenario mapping router. First LLM-branching router: the
ai-recommend / ai-recommend-all endpoints drive the fake Anthropic handler with
study-type-dependent prompts and response shapes.

LLM branching (handler rules key on the system prompt):
  * ai-recommend (single): system is a STRING; expects a JSON ARRAY of
    {scenario_id, recommended, confidence, rationale}. iso26262 vs sotif differ
    only in the system prompt; both parse an array.
  * ai-recommend-all (bulk): ONE call per hazard; system is a LIST of blocks
    (prompt caching). iso26262 uses the DIFF prompt → expects a JSON OBJECT
    {add:[{i,c}], remove:[...]}; sotif uses the full prompt → expects a JSON
    ARRAY, then the route derives add/remove by comparing to the current mapping.

Pinned against source:
  * 503 when ANTHROPIC_API_KEY is empty; 404 hazard-not-found; 422 no scenarios
    / no hazards.
  * scenarios/hazards are keyed by str(_id); response recommendations are
    filtered to valid scenario ids.
  * upsert_mapping status_code=200; 400 on url/body mismatch; removed OS ids
    cascade-delete hara_risk_assessments by {hara_study_id, hazard_id, scenario_id∈removed}.
  * delete_mapping deletes ALL RAs for the hazard first, then the mapping; 404 if
    the mapping was absent.
  * ai-recommend-all keys currently-mapped by mapping.hazard_id == str(hazard _id).
  * GET /locks surfaces BUG #3 (leading-space hazard id) — characterized here,
    with the intended clean-id contract already xfailed in the lock unit tests.

Request bodies use snake_case keys (populate_by_name; the camelCase aliases are
among those pydantic reports as ignored).
"""

import json

from bson import ObjectId
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/hara"


# =============================================================================
# Helpers
# =============================================================================

async def _seed_study(db, *, study_type="iso26262", verified=False) -> str:
    sid = ObjectId()
    doc = {
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": study_type,
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    }
    if verified:
        doc["last_verified_at"] = "2026-01-02T00:00:00"
        doc["needs_reverification"] = False
    await db.hara_studies.insert_one(doc)
    return str(sid)


async def _seed_hazard(db, sid, *, hazard_id="H001", name="Accel", fgl=None) -> str:
    oid = ObjectId()
    await db.hara_hazards.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "hazard_id": hazard_id, "name": name, "description": f"{name} desc",
        "severity": "High", "function_guideword_links": fgl or [],
    })
    return str(oid)


async def _seed_scenario(db, sid, *, osid="OS-1", exposure="E3") -> str:
    oid = ObjectId()
    await db.hara_operating_scenarios.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "operating_scenario_id": osid, "type": "highway",
        "scenario": "cruising", "exposure": exposure,
    })
    return str(oid)


def _mapping_body(sid, hazard_id, os_ids):
    return {
        "hara_study_id": sid, "project_id": "P1", "hazard_id": hazard_id,
        "operating_scenario_ids": os_ids, "updated_by": "u@x.com",
    }


# =============================================================================
# GET MAPPINGS
# =============================================================================

async def test_get_mappings_empty(client, db):
    sid = await _seed_study(db)
    resp = await client.get(f"{BASE}/{sid}/mappings")
    assert resp.status_code == 200
    assert resp.json()["mappings"] == []


# =============================================================================
# UPSERT MAPPING
# =============================================================================

async def test_upsert_creates_mapping(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid, osid="OS-1")
    s2 = await _seed_scenario(db, sid, osid="OS-2")

    resp = await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1, s2]))
    assert resp.status_code == 200
    data = resp.json()
    assert data["hazardId"] == haz
    assert set(data["operatingScenarioIds"]) == {s1, s2}


async def test_upsert_url_body_mismatch_400(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    other = str(ObjectId())
    resp = await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(other, haz, []))
    assert resp.status_code == 400


async def test_upsert_replaces_scenarios(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid, osid="OS-1")
    s2 = await _seed_scenario(db, sid, osid="OS-2")
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1, s2]))
    resp = await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1]))
    assert resp.status_code == 200
    assert set(resp.json()["operatingScenarioIds"]) == {s1}


async def test_upsert_removed_os_cascades_risk_assessments(client, db):
    """When an OS is removed from a mapping, RAs for that (hazard, scenario) are
    deleted; RAs for retained scenarios survive."""
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid, osid="OS-1")
    s2 = await _seed_scenario(db, sid, osid="OS-2")
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1, s2]))

    # An RA for each (hazard, scenario) pair — hazard_id matches the mapping key.
    await db.hara_risk_assessments.insert_one(
        {"hara_study_id": sid, "hazard_id": haz, "scenario_id": s1})
    await db.hara_risk_assessments.insert_one(
        {"hara_study_id": sid, "hazard_id": haz, "scenario_id": s2})

    # Remove s2 from the mapping → its RA should be cascade-deleted.
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1]))

    assert await db.hara_risk_assessments.find_one({"scenario_id": s2}) is None
    assert await db.hara_risk_assessments.find_one({"scenario_id": s1}) is not None


async def test_upsert_flags_verified_study(client, db):
    sid = await _seed_study(db, verified=True)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid)
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1]))
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc["needs_reverification"] is True


# =============================================================================
# DELETE MAPPING
# =============================================================================

async def test_delete_mapping(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid)
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1]))

    resp = await client.delete(f"{BASE}/{sid}/mappings/{haz}?project_id=P1&updated_by=u")
    assert resp.status_code == 200
    assert resp.json()["success"] is True
    assert await db.hara_mappings.find_one({"hara_study_id": sid, "hazard_id": haz}) is None


async def test_delete_mapping_removes_all_hazard_ras(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid)
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s1]))
    await db.hara_risk_assessments.insert_one(
        {"hara_study_id": sid, "hazard_id": haz, "scenario_id": s1})

    await client.delete(f"{BASE}/{sid}/mappings/{haz}?project_id=P1&updated_by=u")
    assert await db.hara_risk_assessments.find_one({"hazard_id": haz}) is None


async def test_delete_mapping_404_when_absent(client, db):
    sid = await _seed_study(db)
    resp = await client.delete(
        f"{BASE}/{sid}/mappings/{ObjectId()}?project_id=P1&updated_by=u")
    assert resp.status_code == 404


# =============================================================================
# AI RECOMMEND (single) — LLM
# =============================================================================

async def test_ai_recommend_iso26262(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid, osid="OS-1")
    s2 = await _seed_scenario(db, sid, osid="OS-2")

    anthropic.add(
        anthropic.system_contains("ISO 26262"),
        json_obj=[
            {"scenario_id": s1, "recommended": True, "confidence": "high", "rationale": "clear link"},
            {"scenario_id": s2, "recommended": False, "confidence": "low", "rationale": "no link"},
        ],
    )
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": haz, "requested_by": "u"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["hazard_id"] == haz
    recs = {r["scenario_id"]: r for r in data["recommendations"]}
    assert recs[s1]["recommended"] is True
    assert recs[s1]["confidence"] == "high"
    assert recs[s2]["recommended"] is False


async def test_ai_recommend_sotif(client, db, anthropic):
    sid = await _seed_study(db, study_type="sotif")
    haz = await _seed_hazard(db, sid, fgl=[
        {"function_name": "AEB", "guideword_name": "LATE"}])
    s1 = await _seed_scenario(db, sid, osid="OS-1")

    anthropic.add(
        anthropic.system_contains("ISO 21448 (SOTIF)"),
        json_obj=[{"scenario_id": s1, "recommended": True, "confidence": "medium",
                   "rationale": "LATE AEB could be triggered here"}],
    )
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": haz, "requested_by": "u"},
    )
    assert resp.status_code == 200
    recs = resp.json()["recommendations"]
    assert len(recs) == 1
    assert recs[0]["scenario_id"] == s1
    assert recs[0]["recommended"] is True


async def test_ai_recommend_filters_unknown_scenario_ids(client, db, anthropic):
    """Recommendations referencing a scenario id not in the study are dropped."""
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid)
    anthropic.add(lambda kw: True, json_obj=[
        {"scenario_id": s1, "recommended": True, "confidence": "high", "rationale": "ok"},
        {"scenario_id": "GHOST", "recommended": True, "confidence": "high", "rationale": "x"},
    ])
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": haz, "requested_by": "u"},
    )
    ids = {r["scenario_id"] for r in resp.json()["recommendations"]}
    assert ids == {s1}


async def test_ai_recommend_404_hazard_missing(client, db, anthropic):
    sid = await _seed_study(db)
    await _seed_scenario(db, sid)
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": str(ObjectId()), "requested_by": "u"},
    )
    assert resp.status_code == 404


async def test_ai_recommend_422_no_scenarios(client, db, anthropic):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": haz, "requested_by": "u"},
    )
    assert resp.status_code == 422


async def test_ai_recommend_502_on_malformed_json(client, db, anthropic):
    """A non-JSON LLM reply → the array extractor raises → 502."""
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    await _seed_scenario(db, sid)
    anthropic.add(lambda kw: True, text="I cannot help with that.")
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": haz, "requested_by": "u"},
    )
    assert resp.status_code == 502


# =============================================================================
# AI RECOMMEND-ALL (bulk) — LLM, per-hazard
# =============================================================================

async def test_ai_recommend_all_iso26262_diff(client, db, anthropic):
    """iso26262 bulk uses the DIFF prompt → object {add,remove}. Seed an existing
    mapping (keyed by the hazard's Mongo _id) so 'remove' has something to act on."""
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    s1 = await _seed_scenario(db, sid, osid="OS-1")
    s2 = await _seed_scenario(db, sid, osid="OS-2")
    # Existing mapping: s2 currently mapped (mapping.hazard_id == str(hazard _id))
    await client.post(f"{BASE}/{sid}/mappings", json=_mapping_body(sid, haz, [s2]))

    anthropic.add(
        anthropic.system_contains("recommend only the changes"),
        json_obj={"add": [{"i": s1, "c": "h"}], "remove": [s2]},
    )
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend-all",
        json={"project_id": "P1", "requested_by": "u"},
    )
    assert resp.status_code == 200
    hazards = resp.json()["hazards"]
    assert len(hazards) == 1
    recs = {r["scenario_id"]: r for r in hazards[0]["recommendations"]}
    # s1 added (confidence expanded h→high), s2 removed
    assert recs[s1]["recommended"] is True
    assert recs[s1]["confidence"] == "high"
    assert recs[s2]["recommended"] is False


async def test_ai_recommend_all_sotif_full(client, db, anthropic):
    """sotif bulk uses the full array prompt; the route derives add/remove by
    comparing to the current mapping. With no existing mapping, a recommended
    scenario becomes an 'add'."""
    sid = await _seed_study(db, study_type="sotif")
    haz = await _seed_hazard(db, sid, fgl=[
        {"function_name": "AEB", "guideword_name": "LATE"}])
    s1 = await _seed_scenario(db, sid, osid="OS-1")

    anthropic.add(
        anthropic.system_contains("ISO 21448 (SOTIF)"),
        json_obj=[{"scenario_id": s1, "recommended": True, "confidence": "high",
                   "rationale": "triggerable"}],
    )
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend-all",
        json={"project_id": "P1", "requested_by": "u"},
    )
    assert resp.status_code == 200
    recs = resp.json()["hazards"][0]["recommendations"]
    assert len(recs) == 1
    assert recs[0]["scenario_id"] == s1
    assert recs[0]["recommended"] is True


async def test_ai_recommend_all_422_no_hazards(client, db, anthropic):
    sid = await _seed_study(db)
    await _seed_scenario(db, sid)
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend-all",
        json={"project_id": "P1", "requested_by": "u"},
    )
    assert resp.status_code == 422


async def test_ai_recommend_all_malformed_json_yields_empty_recs(client, db, anthropic):
    """Per-hazard, a malformed reply is caught and yields an empty rec list for
    that hazard (the route logs and continues rather than 502-ing the batch)."""
    sid = await _seed_study(db, study_type="iso26262")
    await _seed_hazard(db, sid)
    await _seed_scenario(db, sid)
    anthropic.add(lambda kw: True, text="not json")
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend-all",
        json={"project_id": "P1", "requested_by": "u"},
    )
    assert resp.status_code == 200
    assert resp.json()["hazards"][0]["recommendations"] == []


# =============================================================================
# ANTHROPIC_API_KEY missing → 503
# =============================================================================

async def test_ai_recommend_503_without_key(client, db, anthropic, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    await _seed_scenario(db, sid)
    resp = await client.post(
        f"{BASE}/{sid}/mappings/ai-recommend",
        json={"project_id": "P1", "hazard_id": haz, "requested_by": "u"},
    )
    assert resp.status_code == 503


# =============================================================================
# HAZARD LOCK ENDPOINTS
# =============================================================================

async def test_lock_acquire_and_release(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    acquire = await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userA", "session_id": "s1", "action": "acquire"},
    )
    assert acquire.status_code == 200
    assert acquire.json()["success"] is True

    release = await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userA", "session_id": "s1", "action": "release"},
    )
    assert release.json()["success"] is True


async def test_lock_conflict_reports_holder(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userA", "session_id": "s1", "action": "acquire"},
    )
    conflict = await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userB", "session_id": "s2", "action": "acquire"},
    )
    data = conflict.json()
    assert data["success"] is False
    assert data["lockedBy"] == "userA"
    # cleanup so the in-memory manager doesn't leak into other tests
    await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userA", "session_id": "s1", "action": "release"},
    )


async def test_get_study_locks_reflects_bug3_leading_space(client, db):
    """GET /locks returns get_all_locks_for_study, which currently prefixes each
    hazard id with a leading space (BUG #3). Characterized here; the intended
    clean-id contract is xfailed in test_hazard_locks_pure.py."""
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid)
    await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userA", "session_id": "s1", "action": "acquire"},
    )
    resp = await client.get(f"{BASE}/{sid}/locks")
    assert resp.status_code == 200
    locks = resp.json()["locks"]
    assert locks == {f" {haz}": "userA"}   # leading space — the bug
    # cleanup
    await client.post(
        f"{BASE}/{sid}/hazards/{haz}/lock",
        json={"project_id": "P1", "user_id": "userA", "session_id": "s1", "action": "release"},
    )
    
# =============================================================================
# COVERAGE-LIFT — ai-recommend-all: sotif/iso26262 rec branches, per-hazard
# error arms, 503/422 guards
# =============================================================================

import json as _json_m
from bson import ObjectId as _OID_m

_AIREC = "/api/v1/hara"


async def _mk_study_m(db, *, study_type="sotif") -> str:
    sid = _OID_m()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": study_type,
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


async def _mk_hazard_m(db, sid, *, hazard_id="H001") -> str:
    oid = _OID_m()
    await db.hara_hazards.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "hazard_id": hazard_id, "name": "Accel", "description": "d",
        "function_guideword_links": [],
    })
    return str(oid)


async def _mk_scenario_m(db, sid, *, osid="OS-1") -> str:
    oid = _OID_m()
    await db.hara_operating_scenarios.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "operating_scenario_id": osid, "type": "highway",
        "scenario": "cruising", "exposure": "E4", "exposure_rationale": "common",
    })
    return str(oid)


async def _mk_mapping_m(db, sid, hazard_mongo_id, scenario_mongo_ids):
    """existing_map is keyed by hazard's MONGO _id string; operating_scenario_ids
    hold scenario MONGO _id strings."""
    await db.hara_mappings.insert_one({
        "hara_study_id": sid, "project_id": "P1",
        "hazard_id": hazard_mongo_id,
        "operating_scenario_ids": list(scenario_mongo_ids),
        "updated_by": "u", "rationale_map": {},
    })


def _rec_body():
    return {"project_id": "P1", "requested_by": "u@x.com"}


# ── 503 no API key ─────────────────────────────────────────────────────────────
async def test_airecommend_503_no_key(client, db, monkeypatch):
    from app.config import settings as _s
    monkeypatch.setattr(_s, "ANTHROPIC_API_KEY", "")
    sid = await _mk_study_m(db)
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 503


# ── 422 no scenarios (hazards exist, no scenarios) ─────────────────────────────
async def test_airecommend_422_no_scenarios(client, db):
    sid = await _mk_study_m(db)
    await _mk_hazard_m(db, sid)
    # no scenarios seeded
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 422


# ── sotif: recommend=True unmapped → ADD; unknown sid → skipped (817) ──────────
async def test_airecommend_sotif_add_and_skips_unknown(client, db, anthropic):
    sid = await _mk_study_m(db, study_type="sotif")
    hz = await _mk_hazard_m(db, sid)
    sc = await _mk_scenario_m(db, sid, osid="OS-1")
    anthropic.add(lambda kw: True, text=_json_m.dumps([
        {"scenario_id": sc, "recommended": True, "confidence": "high", "rationale": "fits"},
        {"scenario_id": "ghost-id", "recommended": True, "confidence": "low", "rationale": "x"},
    ]))
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 200
    hazards = resp.json()["hazards"]
    recs = hazards[0]["recommendations"]
    # only the valid sc → ADD; ghost-id skipped (817)
    assert len(recs) == 1
    assert recs[0]["scenario_id"] == sc
    assert recs[0]["recommended"] is True


# ── sotif: recommend=False on a MAPPED scenario → REMOVE branch ────────────────
async def test_airecommend_sotif_remove_branch(client, db, anthropic):
    sid = await _mk_study_m(db, study_type="sotif")
    hz = await _mk_hazard_m(db, sid)
    sc = await _mk_scenario_m(db, sid, osid="OS-1")
    await _mk_mapping_m(db, sid, hz, [sc])   # hz→sc currently mapped (mongo ids)
    anthropic.add(lambda kw: True, text=_json_m.dumps([
        {"scenario_id": sc, "recommended": False, "confidence": "high", "rationale": "no"},
    ]))
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 200
    recs = resp.json()["hazards"][0]["recommendations"]
    assert len(recs) == 1
    assert recs[0]["scenario_id"] == sc
    assert recs[0]["recommended"] is False   # REMOVE


# ── iso26262: add-already-mapped skipped (851), remove-not-mapped skipped (859) ─
async def test_airecommend_iso26262_add_remove_skips(client, db, anthropic):
    sid = await _mk_study_m(db, study_type="iso26262")
    hz = await _mk_hazard_m(db, sid)
    sc_mapped   = await _mk_scenario_m(db, sid, osid="OS-1")
    sc_unmapped = await _mk_scenario_m(db, sid, osid="OS-2")
    await _mk_mapping_m(db, sid, hz, [sc_mapped])   # sc_mapped already mapped
    # diff: 'add' sc_mapped (already mapped → skip 851); 'remove' sc_unmapped
    # (not mapped → skip 859).
    anthropic.add(lambda kw: True, text=_json_m.dumps({
        "add":    [{"i": sc_mapped, "c": "h"}],
        "remove": [sc_unmapped],
    }))
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 200
    recs = resp.json()["hazards"][0]["recommendations"]
    assert recs == []   # both skipped


# ── per-hazard malformed JSON → empty recs, continue ───────────────────────────
async def test_airecommend_malformed_json_empty_recs(client, db, anthropic):
    sid = await _mk_study_m(db, study_type="sotif")
    hz = await _mk_hazard_m(db, sid)
    await _mk_scenario_m(db, sid, osid="OS-1")
    anthropic.add(lambda kw: True, text="not json at all")
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 200
    assert resp.json()["hazards"][0]["recommendations"] == []


# ── per-hazard Anthropic call raises → empty recs, continue ────────────────────
async def test_airecommend_llm_call_raises_empty_recs(client, db, anthropic):
    sid = await _mk_study_m(db, study_type="sotif")
    hz = await _mk_hazard_m(db, sid)
    await _mk_scenario_m(db, sid, osid="OS-1")
    def _raise(_kw):
        raise RuntimeError("provider down")
    anthropic.add(lambda kw: True, responder=_raise)
    resp = await client.post(
        f"{_AIREC}/{sid}/mappings/ai-recommend-all", json=_rec_body())
    assert resp.status_code == 200
    assert resp.json()["hazards"][0]["recommendations"] == []