# tests/integration/test_verification.py
"""
Integration tests for the verify/stage-1..4 routes in
app/api/v1/risk_assessment_router.py (mounted at /api/v1/hara), driving
VerificationService.run_stage_1..4.

LLM choke points live in app.services.text_quality (grammar_fix_batch,
check_assumption_violations, cluster_for_consistency) — the anthropic fixture
patches that module too. Handler predicates key on the system prompt:
  grammar   → "professional editor"
  assumption→ "project ASSUMPTIONS"
  cluster   → "SEVERITY clustering criterion"
Each text_quality function returns a safe empty value on no-key/error, and
grammar_fix_batch drops empty fields before calling, so no-LLM paths are clean.

Stage 1 is pure Mongo (no LLM): dedup hazards/scenarios/assessments, orphan
removal (with an all-would-delete safety abort), and blank-hazardous-event
fill (update existing + create missing mapping pairs).

Stage 3 skips the LLM entirely when no assumptions are configured. Its safety
rule: an LLM patch marking a row not_applicable is BLOCKED (na_blocked++), never
applied — this prevents a bad assumption from wiping data.

Stage 4 skips clustering when <2 eligible rows. With ≥2 it pulls each cluster
member to the cluster median (tie-break-high) and recomputes ASIL.

Response `details` objects serialize camelCase (by_alias=True), e.g.
duplicateHazardsRemoved / naBlocked / skippedNoAssumptions.

ID formats (per the service docstring): RiskAssessment.hazard_id is the
user-facing id ("H001"); RiskAssessment.scenario_id is the scenario's Mongo _id;
HaraMapping.hazard_id is the hazard's Mongo _id. Blank-fill and orphan checks
resolve mapping(mongo) → hazard user id via the hazards collection.
"""

from datetime import datetime, timedelta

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


async def _seed_hazard(db, sid, *, hazard_id="H001", name="Accel",
                       description="desc", created_at=None) -> str:
    oid = ObjectId()
    await db.hara_hazards.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "hazard_id": hazard_id, "name": name, "description": description,
        "severity": "High", "function_guideword_links": [],
        "created_at": created_at or datetime.utcnow(),
    })
    return str(oid)


async def _seed_scenario(db, sid, *, osid="OS-1", scenario="cruising",
                         exposure="E4", exposure_rationale="common",
                         created_at=None) -> str:
    oid = ObjectId()
    await db.hara_operating_scenarios.insert_one({
        "_id": oid, "project_id": "P1", "hara_study_id": sid,
        "operating_scenario_id": osid, "type": "highway",
        "scenario": scenario, "exposure": exposure,
        "exposure_rationale": exposure_rationale,
        "created_at": created_at or datetime.utcnow(),
    })
    return str(oid)


async def _seed_mapping(db, sid, hazard_mongo_id, scenario_ids):
    await db.hara_mappings.insert_one({
        "hara_study_id": sid, "project_id": "P1",
        "hazard_id": hazard_mongo_id,
        "operating_scenario_ids": list(scenario_ids),
        "updated_by": "u", "rationale_map": {},
    })


async def _seed_ra(db, sid, *, hazard_id="H001", scenario_id="s1", **fields) -> str:
    oid = ObjectId()
    doc = {
        "_id": oid, "hara_study_id": sid, "hazard_id": hazard_id,
        "scenario_id": scenario_id,
        "exposure": "E4", "severity": "S3", "controllability": "C3",
        "asil": "ASIL D", "not_applicable": False, "is_generated": True,
        "status": "in_progress", "hazardous_event": "collision",
        "comments": [], "change_log": [],
        "created_at": datetime.utcnow(), "updated_at": datetime.utcnow(),
    }
    doc.update(fields)
    await db.hara_risk_assessments.insert_one(doc)
    return str(oid)


async def _seed_vehicle_info(db, sid, *, assumptions=None):
    await db.hara_vehicle_info.insert_one({
        "hara_study_id": sid, "vehicle_type": "passenger_car",
        "automation_type": "", "max_speed": 180,
        "assumptions": assumptions or [],
    })


def _body():
    return {"project_id": "P1", "requested_by": "u@x.com"}


# =============================================================================
# STAGE 1 — data integrity (no LLM)
# =============================================================================

async def test_stage1_dedupes_hazards(client, db):
    sid = await _seed_study(db)
    t0 = datetime.utcnow()
    # Two hazards with the same user-facing hazard_id → the later one is a dup.
    keep = await _seed_hazard(db, sid, hazard_id="H001", created_at=t0)
    dup  = await _seed_hazard(db, sid, hazard_id="H001", created_at=t0 + timedelta(seconds=5))
    await _seed_mapping(db, sid, dup, [])   # dup's mapping should also be removed

    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    data = resp.json()
    assert data["details"]["duplicateHazardsRemoved"] == 1
    remaining = await db.hara_hazards.find({"hara_study_id": sid}).to_list(None)
    assert [str(h["_id"]) for h in remaining] == [keep]
    assert await db.hara_mappings.find_one({"hazard_id": dup}) is None


async def test_stage1_dedupes_assessments(client, db):
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    # Two RAs for the same (hazard, scenario) pair → one removed.
    await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1", is_generated=True)
    await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1", is_generated=False)
    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["duplicateAssessmentsRemoved"] == 1
    assert await db.hara_risk_assessments.count_documents(
        {"hara_study_id": sid, "hazard_id": "H001", "scenario_id": "s1"}) == 1


async def test_stage1_removes_orphan_assessments(client, db):
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid, hazard_id="H001")
    scen = await _seed_scenario(db, sid)
    # One valid RA + one orphan (hazard_id that no hazard has).
    await _seed_ra(db, sid, hazard_id="H001", scenario_id=scen)
    await _seed_ra(db, sid, hazard_id="H999", scenario_id=scen)
    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["orphanAssessmentsRemoved"] == 1
    assert await db.hara_risk_assessments.find_one(
        {"hara_study_id": sid, "hazard_id": "H999"}) is None
    assert await db.hara_risk_assessments.find_one(
        {"hara_study_id": sid, "hazard_id": "H001"}) is not None


async def test_stage1_orphan_sweep_aborts_when_all_would_delete(client, db):
    """SAFETY: if every assessment looks orphaned (e.g. an id-format mismatch),
    the sweep aborts rather than wiping the study."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_scenario(db, sid)
    # Both RAs reference hazard ids no hazard has → ALL would be orphaned.
    await _seed_ra(db, sid, hazard_id="GHOST1", scenario_id="s1")
    await _seed_ra(db, sid, hazard_id="GHOST2", scenario_id="s2")
    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["orphanAssessmentsRemoved"] == 0
    # Nothing deleted — the abort protected the data.
    assert await db.hara_risk_assessments.count_documents({"hara_study_id": sid}) == 2


async def test_stage1_fills_blank_hazardous_event(client, db):
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1", hazardous_event="")
    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["blankHazardousEventsFilled"] >= 1
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["hazardous_event"] == "No Hazardous Event"


async def test_stage1_creates_missing_assessment_for_mapping_pair(client, db):
    """A mapping pair with no assessment yet gets a stub row created."""
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid, hazard_id="H001")
    scen = await _seed_scenario(db, sid)
    await _seed_mapping(db, sid, haz, [scen])   # pair exists, but no RA
    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one(
        {"hara_study_id": sid, "hazard_id": "H001", "scenario_id": scen})
    assert ra is not None
    assert ra["hazardous_event"] == "No Hazardous Event"
    assert ra["is_generated"] is False


# =============================================================================
# STAGE 2 — text quality (deterministic passes isolated; grammar stubbed to {})
# =============================================================================

async def test_stage2_expands_abbreviation_and_converts_units(client, db, anthropic):
    """Deterministic passes: an abbreviation is expanded on first use and an
    imperial unit is converted. Grammar LLM returns {} so only the pure passes
    contribute."""
    anthropic.add(anthropic.system_contains("professional editor"), json_obj={})

    sid = await _seed_study(db)
    # Scenario carries an abbreviation (AEB) and an imperial unit (60 mph).
    await _seed_scenario(db, sid, scenario="AEB engages at 60 mph on the highway",
                         exposure_rationale="common")
    await _seed_hazard(db, sid, hazard_id="H001", description="brake fault")

    resp = await client.post(f"{BASE}/{sid}/verify/stage-2", json=_body())
    assert resp.status_code == 200
    scen = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    # AEB expanded on first use, mph → km/h
    assert "Autonomous Emergency Braking (AEB)" in scen["scenario"]
    assert "km/h" in scen["scenario"]
    assert "mph" not in scen["scenario"]


async def test_stage2_skips_stage1_stub_rows(client, db, anthropic):
    """An assessment whose hazardous_event is the Stage-1 stub is skipped by
    Stage 2 (not grammar-checked, not modified)."""
    anthropic.add(anthropic.system_contains("professional editor"), json_obj={})
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", description="d")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                         hazardous_event="No Hazardous Event")
    resp = await client.post(f"{BASE}/{sid}/verify/stage-2", json=_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["hazardous_event"] == "No Hazardous Event"   # untouched


async def test_stage2_applies_grammar_correction(client, db, anthropic):
    """When the grammar LLM returns a corrected field, it is persisted."""
    anthropic.add(anthropic.system_contains("professional editor"),
                  json_obj={"description": "The brake system fails."})
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", description="the brake system fail")
    resp = await client.post(f"{BASE}/{sid}/verify/stage-2", json=_body())
    assert resp.status_code == 200
    haz = await db.hara_hazards.find_one({"hara_study_id": sid})
    assert haz["description"] == "The brake system fails."


# =============================================================================
# STAGE 3 — assumption compliance
# =============================================================================

async def test_stage3_skipped_without_assumptions(client, db, anthropic):
    """No assumptions configured → LLM sweep skipped, no calls, no changes."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1")
    await _seed_vehicle_info(db, sid, assumptions=[])
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["skippedNoAssumptions"] is True
    assert anthropic.call_count == 0


async def test_stage3_applies_severity_correction_and_recomputes_asil(client, db, anthropic):
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", description="d")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                         severity="S3", controllability="C3", exposure="E4", asil="ASIL D")
    await _seed_vehicle_info(db, sid, assumptions=[
        {"assumption_id": "AS-001", "description": "Speed limited to 30 km/h"}])

    # LLM lowers severity to S1 citing the assumption → ASIL recomputed (E4+S1+C3=8 → ASIL B).
    anthropic.add(anthropic.system_contains("project ASSUMPTIONS"), json_obj={
        aid: {"severity": "S1",
              "severity_rationale": "Limited to 30 km/h per assumption AS-001",
              "violation_summary": "Severity too high for the speed-limited assumption"},
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["severity"] == "S1"
    assert ra["asil"] == "ASIL B"


async def test_stage3_blocks_not_applicable_patch(client, db, anthropic):
    """SAFETY: an LLM patch marking a row not_applicable is blocked (counted as
    na_blocked), never applied — protects against data-wiping assumptions."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", description="d")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1", not_applicable=False)
    await _seed_vehicle_info(db, sid, assumptions=[
        {"assumption_id": "AS-001", "description": "Highway only"}])

    anthropic.add(anthropic.system_contains("project ASSUMPTIONS"), json_obj={
        aid: {"not_applicable": True,
              "not_applicable_reason": "Scenario is off-highway; incompatible with AS-001",
              "violation_summary": "Off-highway scenario"},
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["naBlocked"] == 1
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["not_applicable"] is False   # NOT wiped


# =============================================================================
# STAGE 4 — score consistency
# =============================================================================

async def test_stage4_too_few_rows_no_clustering(client, db, anthropic):
    """Fewer than 2 eligible rows → clustering skipped, no LLM call."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1")
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    assert resp.json()["stage"] == 4
    assert anthropic.call_count == 0


async def test_stage4_normalizes_severity_to_cluster_median(client, db, anthropic):
    """Three rows clustered on severity → pulled to the median (tie-break-high),
    and ASIL recomputed for the changed rows."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    a1 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                        severity="S1", controllability="C3", exposure="E4")
    a2 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s2",
                        severity="S3", controllability="C3", exposure="E4")
    a3 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s3",
                        severity="S3", controllability="C3", exposure="E4")

    # Cluster all three on severity. Ranks [1,3,3] → median idx 1 (of sorted) → S3.
    anthropic.add(anthropic.system_contains("SEVERITY clustering criterion"), json_obj={
        "severity_clusters": [[a1, a2, a3]],
        "controllability_clusters": [],
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    ra1 = await db.hara_risk_assessments.find_one({"_id": ObjectId(a1)})
    # a1 pulled S1 → S3; E4+S3+C3=10 → ASIL D
    assert ra1["severity"] == "S3"
    assert ra1["asil"] == "ASIL D"


async def test_stage4_iso12100_skips_controllability_clustering(client, db, anthropic):
    """ISO 12100 has no controllability axis; a controllability cluster is
    ignored while severity clustering still applies."""
    sid = await _seed_study(db, study_type="iso12100")
    await _seed_hazard(db, sid, hazard_id="H001")
    # iso12100 rows: S1/S2 severity, frequency-based, no controllability.
    a1 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                        severity="S1", controllability=None, exposure=None,
                        frequency="F2", possibility_of_avoidance="P2", plr="c")
    a2 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s2",
                        severity="S2", controllability=None, exposure=None,
                        frequency="F2", possibility_of_avoidance="P2", plr="d")

    anthropic.add(anthropic.system_contains("SEVERITY clustering criterion"), json_obj={
        "severity_clusters": [[a1, a2]],
        "controllability_clusters": [[a1, a2]],   # should be ignored for iso12100
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    # Both severities S1/S2, median tie-break-high → S2; plr re-derived.
    ra1 = await db.hara_risk_assessments.find_one({"_id": ObjectId(a1)})
    assert ra1["severity"] == "S2"
    
# =============================================================================
# COVERAGE-LIFT — SOTIF / iso12100 verify arms
# =============================================================================

async def _seed_machine_info(db, sid, *, assumptions=None):
    await db.hara_machine_info.insert_one({
        "hara_study_id": sid, "assumptions": assumptions or [],
    })


async def _seed_crash_stat(db, *, vehicle_type="passenger_car",
                           hazard_category="rear_end", region="USA",
                           b_km=1_000_000, total=5000):
    await db.crash_statistics.insert_one({
        "region": region, "vehicle_type": vehicle_type,
        "hazard_category": hazard_category,
        "b_km": b_km, "counts": {"total": total},
        "confidence": "high", "data_year": 2023, "source": "NHTSA CRSS",
    })


# ── Stage 3 SOTIF: missing-crash-type count (Mongo count, no LLM) ─────────────

async def test_stage3_sotif_counts_missing_crash_types(client, db, anthropic):
    """SOTIF stage 3 always runs the missing-crash-type completeness sweep, even
    with no assumptions. Applicable, non-stub RAs without crash_type are counted."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid, assumptions=[])   # no assumptions → LLM sweep skipped
    await _seed_ra(db, sid, scenario_id="s1", crash_type=None)
    await _seed_ra(db, sid, scenario_id="s2", crash_type=None)
    await _seed_ra(db, sid, scenario_id="s3", crash_type="rear_end")

    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["missingCrashTypes"] == 2
    assert anthropic.call_count == 0


# ── Stage 3 iso12100: assumption sweep → PLr re-derive ────────────────────────

async def test_stage3_iso12100_rederives_plr(client, db, anthropic):
    """An iso12100 assumption sweep that lowers severity re-derives PLr from
    S×F×P. Assumptions live in hara_machine_info for iso12100."""
    sid = await _seed_study(db, study_type="iso12100")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_machine_info(db, sid, assumptions=[
        {"assumption_id": "AS-001", "description": "Guard interlock always fitted"}])
    aid = await _seed_ra(db, sid, scenario_id="s1", severity="S2", controllability=None,
                         exposure=None, frequency="F2", possibility_of_avoidance="P2",
                         plr="PLe")   # S2·F2·P2 → PLe currently

    # LLM lowers severity to S1 → S1·F2·P2 → PLc.
    anthropic.add(anthropic.system_contains("project ASSUMPTIONS"), json_obj={
        aid: {"severity": "S1",
              "severity_rationale": "Interlock reduces exposure per AS-001",
              "violation_summary": "Severity overstated given the interlock"},
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["severity"] == "S1"
    assert ra["plr"] == "PLc"


# ── Stage 4 SOTIF: crash-type mismatch auto-correct ───────────────────────────

async def test_stage4_sotif_autocorrects_ai_suggested_crash_type(client, db, anthropic):
    """A single applicable RA whose crash_type was AI-suggested; the stage-4 LLM
    predicts a DIFFERENT type → auto-corrected via the AC cascade (recomputes AC)."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid)   # vehicle_type passenger_car
    # Stats for the SUGGESTED (corrected) type so update_crash_type can recompute.
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="pedestrian",
                           b_km=250_000, total=1200)
    aid = await _seed_ra(db, sid, scenario_id="s1", severity="S3",
                         crash_type="rear_end", crash_type_ai_suggested=True)

    # <2 eligible rows → clustering skipped; only the crash-type LLM fires.
    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"),
                  json_obj={"crash_type": "pedestrian", "rationale": "strikes a pedestrian"})

    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["crashTypeMismatchesCorrected"] == 1
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["crash_type"] == "pedestrian"       # cascade applied the correction
    assert ra["ac"]["B_km"] == 250_000            # AC recomputed for the new type


# ── Stage 4 SOTIF: crash-type mismatch flag-only (manually set) ───────────────

async def test_stage4_sotif_flags_manual_crash_type(client, db, anthropic):
    """When crash_type was set manually (crash_type_ai_suggested=False), a
    predicted mismatch is FLAGGED, not auto-corrected."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, scenario_id="s1", severity="S3",
                         crash_type="rear_end", crash_type_ai_suggested=False)

    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"),
                  json_obj={"crash_type": "pedestrian", "rationale": "strikes a pedestrian"})

    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["crashTypeMismatchesFlagged"] == 1
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["crash_type"] == "rear_end"         # NOT changed — flag only


# ── Orchestrator: run_all_stages (internal, no HTTP route) ────────────────────

async def test_run_all_stages_orchestrator(client, db, anthropic):
    """run_all_stages runs 1→4 in sequence and persists verify state on the study,
    clearing needs_reverification. Called directly — there is no HTTP endpoint."""
    from app.services.verification_service import VerificationService

    sid = await _seed_study(db)   # iso26262, no assumptions → stage-3 LLM skipped
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1")
    await _seed_vehicle_info(db, sid, assumptions=[])
    # Stage 2 grammar + stage 4 (<2 rows skips clustering); stub the grammar call.
    anthropic.add(anthropic.system_contains("professional editor"), json_obj={})

    svc = VerificationService(db)
    result = await svc.run_all_stages(sid, fire_webhooks=False)

    assert len(result["stages"]) == 4
    assert "total_fixes" in result
    study = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert study["needs_reverification"] is False
    assert "last_verify_result" in study
    
# =============================================================================
# COVERAGE-LIFT — stage-1 scenario dedup, stage-3 na-indices/QM-clear, stage-4
# crash-type skip arms, run_all_stages webhook branch
# =============================================================================

# A. _dedupe_scenarios_per_hazard (212-246) — entire sub-check untested
async def test_stage1_dedupes_scenarios_per_hazard(client, db):
    """A mapping listing two scenarios that share the same user-facing
    operating_scenario_id → the later one is removed from the mapping,
    its rationale_map entry unset, and its assessment deleted."""
    sid = await _seed_study(db)
    haz = await _seed_hazard(db, sid, hazard_id="H001")
    # Two scenario docs with the SAME operating_scenario_id ("OS-1").
    t0 = datetime.utcnow()
    keep = await _seed_scenario(db, sid, osid="OS-1", created_at=t0)
    dup  = await _seed_scenario(db, sid, osid="OS-1",
                                created_at=t0 + timedelta(seconds=5))
    await db.hara_mappings.insert_one({
        "hara_study_id": sid, "project_id": "P1",
        "hazard_id": haz,   # hazard's mongo id
        "operating_scenario_ids": [keep, dup],
        "rationale_map": {keep: "r-keep", dup: "r-dup"},
        "updated_by": "u",
    })
    # An assessment for the duplicate scenario (hazard_id = user-facing H001).
    await _seed_ra(db, sid, hazard_id="H001", scenario_id=dup)

    resp = await client.post(f"{BASE}/{sid}/verify/stage-1", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["duplicateScenariosRemoved"] == 1
    mapping = await db.hara_mappings.find_one({"hazard_id": haz})
    assert mapping["operating_scenario_ids"] == [keep]     # dup pulled
    assert dup not in mapping.get("rationale_map", {})     # rationale unset
    # dup's assessment deleted
    assert await db.hara_risk_assessments.find_one(
        {"hara_study_id": sid, "scenario_id": dup}) is None


# B. stage-3 na_blocked WITH violated_assumption_indices → flagged_assumption_ids
async def test_stage3_na_blocked_flags_assumption_ids(client, db, anthropic):
    """A blocked N/A patch that cites violated_assumption_indices populates
    details.flaggedAssumptionIds with the corresponding assumption_id."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", description="d")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1", not_applicable=False)
    await _seed_vehicle_info(db, sid, assumptions=[
        {"assumption_id": "AS-042", "description": "Highway only"}])
    anthropic.add(anthropic.system_contains("project ASSUMPTIONS"), json_obj={
        aid: {"not_applicable": True,
              "not_applicable_reason": "off-highway",
              "violation_summary": "off-highway",
              "violated_assumption_indices": [1]},   # 1-based → AS-042
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    d = resp.json()["details"]
    assert d["naBlocked"] == 1
    assert d["flaggedAssumptionIds"] == ["AS-042"]


# C. stage-3 iso26262 QM-clear — severity drop to QM clears the safety goal
async def test_stage3_qm_clears_safety_goal(client, db, anthropic):
    """When a stage-3 severity correction drives ASIL to QM, the safety goal /
    id / safe_state are cleared."""
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001", description="d")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                         exposure="E4", severity="S3", controllability="C3",
                         asil="ASIL D", safety_goal="Prevent X",
                         safety_goal_id="SG-001", safe_state="safe")
    await _seed_vehicle_info(db, sid, assumptions=[
        {"assumption_id": "AS-001", "description": "Stationary only"}])
    # Drop severity to S0 → compute_asil → QM → clears goal.
    anthropic.add(anthropic.system_contains("project ASSUMPTIONS"), json_obj={
        aid: {"severity": "S0",
              "severity_rationale": "Stationary per AS-001",
              "violation_summary": "no motion"},
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["asil"] == "QM"
    assert ra["safety_goal"] is None
    assert ra["safety_goal_id"] is None
    assert ra["safe_state"] is None


# D1. stage-4 sotif crash-type SKIP — no vehicle_type configured
async def test_stage4_sotif_crash_type_skipped_no_vehicle_type(client, db, anthropic):
    """SOTIF stage-4 with <2 rows and NO vehicle_type → crash-type detection
    early-returns (no vehicle_type guard); no crash-type LLM call."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await db.hara_vehicle_info.insert_one({
        "hara_study_id": sid, "vehicle_type": None,
        "automation_type": "", "max_speed": 180, "assumptions": []})
    await _seed_ra(db, sid, scenario_id="s1", crash_type="rear_end",
                   crash_type_ai_suggested=True)
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    d = resp.json()["details"]
    assert d["crashTypeMismatchesCorrected"] == 0
    assert d["crashTypeMismatchesFlagged"] == 0
    assert anthropic.call_count == 0    # skipped before any LLM call


# D2. stage-4 sotif crash-type SKIP — eligible list empty (rows lack crash_type)
async def test_stage4_sotif_crash_type_no_eligible(client, db, anthropic):
    """SOTIF stage-4 where the single row has NO crash_type → eligible is empty →
    early return, no LLM call (a mismatch needs a current crash_type to compare)."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid)   # vehicle_type set
    await _seed_ra(db, sid, scenario_id="s1", crash_type=None)
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    assert resp.json()["details"]["crashTypeMismatchesCorrected"] == 0
    assert anthropic.call_count == 0


# D3. stage-4 sotif crash-type — LLM predicts SAME type → no mismatch (continue arm)
async def test_stage4_sotif_crash_type_same_no_change(client, db, anthropic):
    """LLM predicts the SAME crash_type as stored → no correction, no flag."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, scenario_id="s1", severity="S3",
                         crash_type="rear_end", crash_type_ai_suggested=True)
    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"),
                  json_obj={"crash_type": "rear_end", "rationale": "same"})
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    d = resp.json()["details"]
    assert d["crashTypeMismatchesCorrected"] == 0
    assert d["crashTypeMismatchesFlagged"] == 0
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["crash_type"] == "rear_end"   # unchanged


# E. run_all_stages with fire_webhooks=True → webhook branch (1099-1141)
async def test_run_all_stages_fires_webhook(client, db, anthropic):
    """run_all_stages with fire_webhooks=True + project_id + requested_by runs the
    webhook-firing branch. The webhook helper no-ops without COLLABORATION_BACKEND_URL
    (logged), so this exercises the branch without a real HTTP call."""
    from app.services.verification_service import VerificationService
    sid = await _seed_study(db)
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1")
    await _seed_vehicle_info(db, sid, assumptions=[])
    anthropic.add(anthropic.system_contains("professional editor"), json_obj={})

    svc = VerificationService(db)
    result = await svc.run_all_stages(
        sid, fire_webhooks=True, project_id="P1", requested_by="u@x.com")
    assert len(result["stages"]) == 4
    study = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert study["needs_reverification"] is False
    assert study["last_verified_by"] == "u@x.com"
    
# =============================================================================
# COVERAGE-LIFT #2 — sotif stage-3 recompute, _detect skip/exception arms,
# stage-4 iso12100 recompute
# =============================================================================

# #1 — sotif stage-3 WITH assumptions → unreasonable_risk recompute + goal clear
async def test_stage3_sotif_recompute_clears_goal(client, db, anthropic):
    """SOTIF stage-3 with assumptions configured: an LLM severity drop to S0 flips
    unreasonable_risk to False, which clears the safety goal / id / safe_state."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001", description="d")
    aid = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                         severity="S3", controllability="C3",
                         unreasonable_risk=True, asil=None,
                         safety_goal="Prevent X", safety_goal_id="SG-001",
                         safe_state="safe", crash_type="rear_end")
    await _seed_vehicle_info(db, sid, assumptions=[
        {"assumption_id": "AS-001", "description": "Stationary only"}])
    # LLM lowers severity to S0 → unreasonable_risk False → goal cleared.
    anthropic.add(anthropic.system_contains("project ASSUMPTIONS"), json_obj={
        aid: {"severity": "S0",
              "severity_rationale": "Stationary per AS-001",
              "violation_summary": "no motion"},
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-3", json=_body())
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["severity"] == "S0"
    assert ra["unreasonable_risk"] is False
    assert ra["safety_goal"] is None
    assert ra["safety_goal_id"] is None


# #2 — _detect_sotif skip arms via direct call + monkeypatched ac_service
async def test_detect_sotif_skips_when_validate_raises(db, monkeypatch):
    """_detect_sotif_crash_type_mismatches returns early (no-op) when
    ac_service._validate_sotif raises (not a SOTIF study)."""
    from app.services.verification_service import VerificationService
    from app.models.verification import Stage4Details
    sid = await _seed_study(db, study_type="iso26262")
    svc = VerificationService(db)

    async def _boom(_sid):
        raise ValueError("not sotif")
    monkeypatch.setattr(svc.ac_service, "_validate_sotif", _boom)

    details = Stage4Details()
    await svc._detect_sotif_crash_type_mismatches(sid, details)   # must not raise
    assert details.crash_type_mismatches_corrected == 0
    assert details.crash_type_mismatches_flagged == 0


async def test_detect_sotif_skips_when_client_unavailable(db, monkeypatch):
    """Returns early when the Claude client can't be constructed (no key)."""
    from app.services.verification_service import VerificationService
    from app.models.verification import Stage4Details
    sid = await _seed_study(db, study_type="sotif")
    svc = VerificationService(db)

    async def _ok(_sid):
        return None
    async def _vt(_sid):
        return "passenger_car"
    def _client_boom():
        raise ValueError("no api key")
    monkeypatch.setattr(svc.ac_service, "_validate_sotif", _ok)
    monkeypatch.setattr(svc.ac_service, "_get_vehicle_type", _vt)
    monkeypatch.setattr(svc.ac_service, "_get_client", _client_boom)

    details = Stage4Details()
    await svc._detect_sotif_crash_type_mismatches(sid, details)
    assert details.crash_type_mismatches_corrected == 0


# #3 — _suggest per-row exception + auto-correct exception (swallowed, logged)
async def test_detect_sotif_suggest_exception_swallowed(db, monkeypatch, anthropic):
    """When _suggest_crash_type raises for a row, it's caught (returns None) and
    the row is skipped — no correction, no crash."""
    from app.services.verification_service import VerificationService
    from app.models.verification import Stage4Details
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid)
    await _seed_ra(db, sid, scenario_id="s1", severity="S3",
                   crash_type="rear_end", crash_type_ai_suggested=True)
    svc = VerificationService(db)

    async def _ok(_sid):
        return None
    async def _vt(_sid):
        return "passenger_car"
    def _client():
        return object()
    async def _suggest_boom(_client, _a):
        raise RuntimeError("suggest failed")
    monkeypatch.setattr(svc.ac_service, "_validate_sotif", _ok)
    monkeypatch.setattr(svc.ac_service, "_get_vehicle_type", _vt)
    monkeypatch.setattr(svc.ac_service, "_get_client", _client)
    monkeypatch.setattr(svc.ac_service, "_suggest_crash_type", _suggest_boom)

    details = Stage4Details()
    await svc._detect_sotif_crash_type_mismatches(sid, details)   # must not raise
    assert details.crash_type_mismatches_corrected == 0
    assert details.crash_type_mismatches_flagged == 0


async def test_detect_sotif_autocorrect_exception_swallowed(db, monkeypatch):
    """When update_crash_type raises during auto-correction, the error is caught
    and logged — the sweep continues without crashing."""
    from app.services.verification_service import VerificationService
    from app.models.verification import Stage4Details
    sid = await _seed_study(db, study_type="sotif")
    await _seed_hazard(db, sid, hazard_id="H001")
    await _seed_vehicle_info(db, sid)
    await _seed_ra(db, sid, scenario_id="s1", severity="S3",
                   crash_type="rear_end", crash_type_ai_suggested=True)
    svc = VerificationService(db)

    async def _ok(_sid):
        return None
    async def _vt(_sid):
        return "passenger_car"
    def _client():
        return object()
    async def _suggest_diff(_client, _a):
        return "pedestrian"    # different → triggers auto-correct
    async def _update_boom(**kw):
        raise RuntimeError("cascade failed")
    monkeypatch.setattr(svc.ac_service, "_validate_sotif", _ok)
    monkeypatch.setattr(svc.ac_service, "_get_vehicle_type", _vt)
    monkeypatch.setattr(svc.ac_service, "_get_client", _client)
    monkeypatch.setattr(svc.ac_service, "_suggest_crash_type", _suggest_diff)
    monkeypatch.setattr(svc.ac_service, "update_crash_type", _update_boom)

    details = Stage4Details()
    await svc._detect_sotif_crash_type_mismatches(sid, details)   # must not raise
    # auto-correct attempted but raised → not counted as corrected
    assert details.crash_type_mismatches_corrected == 0


# #4 — stage-4 iso12100 recompute (clamp + plr) via clustering
async def test_stage4_iso12100_recomputes_plr_after_clustering(client, db, anthropic):
    """ISO 12100 stage-4: severity clustering pulls a row, then PLr is re-derived
    from the clamped severity × frequency × possibility."""
    sid = await _seed_study(db, study_type="iso12100")
    await _seed_hazard(db, sid, hazard_id="H001")
    a1 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s1",
                        severity="S1", controllability=None, exposure=None,
                        frequency="F2", possibility_of_avoidance="P2", plr="PLc")
    a2 = await _seed_ra(db, sid, hazard_id="H001", scenario_id="s2",
                        severity="S2", controllability=None, exposure=None,
                        frequency="F2", possibility_of_avoidance="P2", plr="PLe")
    # Cluster both on severity → median tie-break-high → S2; a1 pulled S1→S2.
    anthropic.add(anthropic.system_contains("SEVERITY clustering criterion"), json_obj={
        "severity_clusters": [[a1, a2]],
        "controllability_clusters": [],
    })
    resp = await client.post(f"{BASE}/{sid}/verify/stage-4", json=_body())
    assert resp.status_code == 200
    ra1 = await db.hara_risk_assessments.find_one({"_id": ObjectId(a1)})
    assert ra1["severity"] == "S2"
    # S2·F2·P2 → PLe (re-derived from the clamped/normalized severity)
    assert ra1["plr"] == "PLe"