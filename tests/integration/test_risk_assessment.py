# tests/integration/test_risk_assessment.py
"""
Integration tests for app/api/v1/risk_assessment_router.py (mounted at
/api/v1/hara) — generate-all pipeline (all three study types), RA CRUD, safety-
goal propagation, and comments. The verify/stage-1..4 routes live in the same
file but are covered in test_verification.py per the build order.

generate_all fires ONE LLM call per (hazard, scenario) pair with exposure set,
in parallel; the handler branches on the system prompt:
  iso26262 → "expert ISO 26262 functional safety engineer specialising"
  sotif    → "ISO 21448 (SOTIF)"
  iso12100 → "ISO 12100 and the" (machinery-safety engineer)
A dedup LLM call fires only when >1 safety goal exists (single-goal path is
LLM-free), so single-pair tests need just the generation rule. compute_asil
returns the display form ("ASIL D" / "QM"): E4+S3+C3 → "ASIL D"; any S0/C0 → "QM".

CONFIRMED BUG (delete_comment): risk_assessment_router.py imports HTTPException
from http.client (not fastapi). The not-found path does
raise HTTPException(status_code=404, detail=...); http.client.HTTPException takes
no such kwargs → TypeError at raise time (never the intended 404). Pinned as
xfail(strict=True) for the intended 404 + a companion characterizing the TypeError.

Query-param routes (update/delete/comments) take updated_by & project_id as
required query params.
"""

import json

from bson import ObjectId
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/hara"


# =============================================================================
# Helpers
# =============================================================================

async def _seed_study(db, *, study_type="iso26262") -> str:
    sid = ObjectId()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": study_type,
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


async def _seed_hazard(db, sid, *, hazard_id="H001", name="Accel", fgl=None) -> str:
    oid = ObjectId()
    await db.hara_hazards.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "hazard_id": hazard_id, "name": name, "description": f"{name} desc",
        "severity": "High", "function_guideword_links": fgl or [],
    })
    return str(oid)


async def _seed_scenario(db, sid, *, osid="OS-1", exposure="E4", frequency=None) -> str:
    oid = ObjectId()
    doc = {
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "operating_scenario_id": osid, "type": "highway",
        "scenario": "cruising", "exposure": exposure,
        "exposure_rationale": "common",
    }
    if frequency is not None:
        doc["frequency"] = frequency
        doc["frequency_rationale"] = "daily"
        doc["exposure"] = None
    await db.hara_operating_scenarios.insert_one(doc)
    return str(oid)


async def _seed_mapping(db, sid, hazard_mongo_id, scenario_ids):
    """A mapping keyed by the hazard's Mongo _id (matches generate_all's join)."""
    await db.hara_mappings.insert_one({
        "hara_study_id": sid, "project_id": "P1",
        "hazard_id": hazard_mongo_id,
        "operating_scenario_ids": scenario_ids,
        "updated_by": "u", "rationale_map": {},
    })


async def _seed_vehicle_info(db, sid, *, automation_type="", assumptions=None, vehicle_type="passenger_car"):
    await db.hara_vehicle_info.insert_one({
        "hara_study_id": sid, "vehicle_type": vehicle_type,
        "automation_type": automation_type, "max_speed": 180,
        "assumptions": assumptions or [],
    })


def _gen_body():
    return {"project_id": "P1", "requested_by": "u@x.com", "force": False}


def _applicable_iso26262(severity="S3", driver_c="C3", sg="Prevent unintended acceleration"):
    return {
        "not_applicable": False, "not_applicable_reason": None,
        "hazardous_event": "Vehicle accelerates unexpectedly",
        "severity": severity, "severity_rationale": "high delta-v",
        "driver_controllability": driver_c,
        "traffic_participant_controllability": driver_c,
        "controllability": driver_c,
        "controllability_rationale": "hard to control",
        "safety_goal": sg, "safe_state": "Vehicle maintains commanded speed",
    }


# =============================================================================
# GENERATE-ALL — guards
# =============================================================================

async def test_generate_all_422_no_hazards(client, db, anthropic):
    sid = await _seed_study(db)
    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 422


async def test_generate_all_no_mappings_generates_nothing(client, db, anthropic):
    """Hazards exist but no mapping → no pairs → generated=0, no LLM call."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid)
    await _seed_scenario(db, sid)
    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    assert resp.json()["generated"] == 0
    assert anthropic.call_count == 0


# =============================================================================
# GENERATE-ALL — iso26262
# =============================================================================

async def test_generate_all_iso26262_applicable(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid, automation_type="")   # non-autonomous → driver_c used

    anthropic.add(anthropic.system_contains("expert ISO 26262"),
                  json_obj=_applicable_iso26262("S3", "C3"))

    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["generated"] == 1
    assert len(data["results"]) == 1

    ra = await db.hara_risk_assessments.find_one({"hara_study_id": sid})
    assert ra["severity"] == "S3"
    assert ra["controllability"] == "C3"
    assert ra["asil"] == "ASIL D"     # E4+S3+C3=10 → display form
    assert ra["safety_goal_id"] == "SG-001"
    assert ra["not_applicable"] is False


async def test_generate_all_iso26262_qm_has_no_safety_goal(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid)

    # S0 forces QM → no safety goal, no safe state
    anthropic.add(anthropic.system_contains("expert ISO 26262"),
                  json_obj=_applicable_iso26262("S0", "C1", sg=None))

    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"hara_study_id": sid})
    assert ra["asil"] == "QM"
    assert ra["safety_goal"] is None
    assert ra["safety_goal_id"] is None


async def test_generate_all_not_applicable(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid)

    anthropic.add(anthropic.system_contains("expert ISO 26262"), json_obj={
        "not_applicable": True,
        "not_applicable_reason": "Hazard cannot physically manifest here",
    })
    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"hara_study_id": sid})
    assert ra["not_applicable"] is True
    assert ra["severity"] is None
    assert ra["asil"] is None


async def test_generate_all_skips_scenario_without_exposure(client, db, anthropic):
    """A mapped scenario with no exposure is skipped (missing_exposure++), no LLM call."""
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure=None)
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid)

    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["generated"] == 0
    assert data["missing_exposure"] == 1
    assert anthropic.call_count == 0


async def test_generate_all_malformed_json_counts_as_failed(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid)

    anthropic.add(anthropic.system_contains("expert ISO 26262"), text="I cannot help")
    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["failed"] == 1
    assert data["generated"] == 0


async def test_generate_all_skips_already_generated_unless_forced(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid)
    anthropic.add(anthropic.system_contains("expert ISO 26262"),
                  json_obj=_applicable_iso26262("S3", "C3"))

    first = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert first.json()["generated"] == 1

    # Second run without force → the existing generated RA is skipped.
    second = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    data = second.json()
    assert data["generated"] == 0
    assert data["skipped"] == 1


# =============================================================================
# GENERATE-ALL — sotif and iso12100 study-type branches
# =============================================================================

async def test_generate_all_sotif(client, db, anthropic):
    sid = await _seed_study(db, study_type="sotif")
    haz = await _seed_hazard(db, sid, fgl=[{"function_name": "AEB", "guideword_name": "LATE"}])
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")

    # SOTIF applicable with unreasonable risk (S3 + C3) → safety goal set.
    anthropic.add(anthropic.system_contains("ISO 21448 (SOTIF)"), json_obj={
        "not_applicable": False, "not_applicable_reason": None,
        "hazardous_event": "LATE AEB → rear-end collision",
        "severity": "S3", "severity_rationale": "high delta-v",
        "driver_controllability": "C3", "traffic_participant_controllability": "C3",
        "controllability": "C3", "controllability_rationale": "sudden",
        "safety_goal": "Prevent delayed braking response",
        "safe_state": "Vehicle brakes within response window",
    })
    # SOTIF pass-2 fires AC generation (vehicle_type set); catch-all handles it.
    anthropic.add(lambda kw: True, json_obj={})

    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    assert resp.json()["generated"] == 1
    ra = await db.hara_risk_assessments.find_one({"hara_study_id": sid})
    assert ra["severity"] == "S3"
    assert ra["unreasonable_risk"] is True
    assert ra["asil"] is None            # SOTIF uses unreasonable_risk, not ASIL


async def test_generate_all_iso12100(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso12100")
    haz = await _seed_hazard(db, sid, name="Blade contact")
    scen = await _seed_scenario(db, sid, osid="T-1", frequency="F2")   # frequency, not exposure
    await _seed_mapping(db, sid, haz, [scen])
    # iso12100 pulls assumptions/limits from machine collections (optional here)

    anthropic.add(anthropic.system_contains("ISO 12100 and the"), json_obj={
        "not_applicable": False, "not_applicable_reason": None,
        "hazardous_event": "Operator hand contacts blade",
        "severity": "S2", "severity_rationale": "amputation risk",
        "possibility_of_avoidance": "P2", "possibility_rationale": "sudden",
    })
    resp = await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())
    assert resp.status_code == 200
    assert resp.json()["generated"] == 1
    ra = await db.hara_risk_assessments.find_one({"hara_study_id": sid})
    assert ra["severity"] == "S2"
    assert ra["possibility_of_avoidance"] == "P2"
    assert ra["plr"] is not None         # server-computed from S×F×P
    assert ra["exposure"] is None


# =============================================================================
# GET
# =============================================================================

async def test_get_risk_assessments(client, db, anthropic):
    sid = await _seed_study(db, study_type="iso26262")
    haz = await _seed_hazard(db, sid)
    scen = await _seed_scenario(db, sid, exposure="E4")
    await _seed_mapping(db, sid, haz, [scen])
    await _seed_vehicle_info(db, sid)
    anthropic.add(anthropic.system_contains("expert ISO 26262"),
                  json_obj=_applicable_iso26262("S3", "C3"))
    await client.post(f"{BASE}/{sid}/risk-assessments/generate-all", json=_gen_body())

    resp = await client.get(f"{BASE}/{sid}/risk-assessments")
    assert resp.status_code == 200
    assert len(resp.json()) == 1


# =============================================================================
# UPDATE / DELETE / mark-reviewed
# =============================================================================

async def _seed_ra(db, sid, **fields) -> str:
    oid = ObjectId()
    doc = {
        "_id": oid, "hara_study_id": sid, "hazard_id": "H001", "scenario_id": "s1",
        "exposure": "E4", "severity": "S3", "controllability": "C3", "asil": "ASIL D",
        "not_applicable": False, "is_generated": True, "status": "in_progress",
        "comments": [], "change_log": [],
    }
    doc.update(fields)
    await db.hara_risk_assessments.insert_one(doc)
    return str(oid)


async def test_update_recomputes_asil(client, db):
    sid = await _seed_study(db, study_type="iso26262")
    aid = await _seed_ra(db, sid)
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}?updated_by=u&project_id=P1",
        json={"controllability": "C1"},   # E4+S3+C1=8 → ASIL B
    )
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["controllability"] == "C1"
    assert ra["asil"] == "ASIL B"


async def test_update_404(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{ObjectId()}?updated_by=u&project_id=P1",
        json={"severity": "S2"},
    )
    assert resp.status_code == 404


async def test_mark_changes_reviewed(client, db):
    sid = await _seed_study(db)
    aid = await _seed_ra(db, sid)
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/mark-changes-reviewed")
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra.get("change_log_reviewed_at") is not None


async def test_delete_risk_assessment(client, db):
    sid = await _seed_study(db)
    aid = await _seed_ra(db, sid)
    resp = await client.delete(
        f"{BASE}/{sid}/risk-assessments/{aid}?updated_by=u&project_id=P1")
    assert resp.status_code == 200
    assert await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)}) is None


async def test_delete_risk_assessment_404(client, db):
    sid = await _seed_study(db)
    resp = await client.delete(
        f"{BASE}/{sid}/risk-assessments/{ObjectId()}?updated_by=u&project_id=P1")
    assert resp.status_code == 404


# =============================================================================
# COMMENTS
# =============================================================================

async def test_add_comment(client, db):
    sid = await _seed_study(db)
    aid = await _seed_ra(db, sid)
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/comments?updated_by=u&project_id=P1",
        json={"user_id": "u1", "user_name": "Alice", "text": "looks off", "parent_id": None},
    )
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert len(ra["comments"]) == 1
    assert ra["comments"][0]["text"] == "looks off"


async def test_add_comment_404(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{ObjectId()}/comments?updated_by=u&project_id=P1",
        json={"user_id": "u1", "user_name": "A", "text": "x", "parent_id": None},
    )
    assert resp.status_code == 404


# =============================================================================
# delete_comment — CONFIRMED BUG (http.client.HTTPException)
# =============================================================================

async def test_delete_comment_not_found_raises_typeerror(client, db):
    """Companion characterization: the not-found path constructs
    http.client.HTTPException(status_code=..., detail=...), which raises
    TypeError (that class takes no such kwargs). Under ASGITransport this
    surfaces as a raised TypeError rather than a 404 response."""
    sid = await _seed_study(db)
    with pytest.raises(TypeError):
        await client.delete(
            f"{BASE}/{sid}/risk-assessments/{ObjectId()}/comments/c1"
            f"?updated_by=u&project_id=P1"
        )


@pytest.mark.xfail(
    strict=True,
    reason="delete_comment imports HTTPException from http.client, not fastapi; "
           "the not-found path raises TypeError instead of returning 404.",
)
async def test_delete_comment_should_404_when_assessment_missing(client, db):
    """Intended contract: deleting a comment on a missing assessment → 404."""
    sid = await _seed_study(db)
    resp = await client.delete(
        f"{BASE}/{sid}/risk-assessments/{ObjectId()}/comments/c1"
        f"?updated_by=u&project_id=P1"
    )
    assert resp.status_code == 404


async def test_delete_comment_removes_comment_and_descendants(client, db):
    """Happy path (assessment exists): delete_comment removes the target comment
    and its threaded descendants. This exercises the non-buggy branch."""
    sid = await _seed_study(db)
    aid = await _seed_ra(db, sid, comments=[
        {"id": "c1", "user_id": "u", "user_name": "A", "text": "root", "parent_id": None},
        {"id": "c2", "user_id": "u", "user_name": "A", "text": "child", "parent_id": "c1"},
        {"id": "c3", "user_id": "u", "user_name": "A", "text": "other", "parent_id": None},
    ])
    resp = await client.delete(
        f"{BASE}/{sid}/risk-assessments/{aid}/comments/c1?updated_by=u&project_id=P1")
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    remaining = {c["id"] for c in ra["comments"]}
    assert remaining == {"c3"}   # c1 and its child c2 removed