# tests/integration/test_acceptance_criteria.py
"""
Integration tests for app/api/v1/acceptance_criteria.py — ISO 21448 SOTIF
acceptance-criteria routes.

Two routers, mounted separately in main.py:
  router      @ /api/v1        → GET /statistics/baseline
  hara_router @ /api/v1/hara   → the per-assessment AC endpoints

Every hara_router endpoint calls _validate_sotif first: 404 if the study is
missing, 400 if study_type != "sotif".

The stats collections are queried through StatisticsRepository, which maps the
SLIKWORKS vehicle_type to a stats-DB label before querying:
  passenger_car → passenger_car,  mid_size_truck → medium_truck, …
So seed docs use the MAPPED label. get_baseline filters
{region, vehicle_type(mapped), hazard_category}; get_vmt {region, vehicle_type}.

Formula (pure, already unit-tested): AH = 1/(B·Y), T = round(−ln(1−α)·B·Y);
S→Y = {S0:2, S1:5, S2:10, S3:20}; default α = 0.95. Seeding crash_type on the
assessment avoids the LLM crash-type suggestion entirely; one test exercises the
suggest path via a handler rule on "expert ISO 21448 SOTIF".

CONFIRMED BUG (regenerate_statement): the router calls
svc.regenerate_statement(...), but AcceptanceCriteriaService has no such method
(statement generation was removed — AC is now formula-only). The call raises
AttributeError → 500 (surfaced as a raised AttributeError under ASGITransport).
Pinned as xfail(strict=True) for the intended 200 + a companion characterization.

Request bodies use camelCase (projectId/requestedBy/updatedBy/crashType/Y/alpha)
— these models set populate_by_name, and camelCase is the alias-bound form.
_format responses are camelCase.
"""

import math

from bson import ObjectId
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/hara"
STATS = "/api/v1"

_ALPHA = 0.95


# =============================================================================
# Helpers
# =============================================================================

async def _seed_study(db, *, study_type="sotif") -> str:
    sid = ObjectId()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": study_type,
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


async def _seed_vehicle_info(db, sid, *, vehicle_type="passenger_car"):
    await db.hara_vehicle_info.insert_one({
        "hara_study_id": sid, "vehicle_type": vehicle_type,
        "automation_type": "", "max_speed": 180, "assumptions": [],
    })


async def _seed_crash_stat(db, *, vehicle_type="passenger_car",
                           hazard_category="rear_end", region="USA",
                           b_km=1_000_000, total=5000):
    """Seed with the MAPPED (stats-DB) vehicle_type label."""
    await db.crash_statistics.insert_one({
        "region": region, "vehicle_type": vehicle_type,
        "hazard_category": hazard_category,
        "b_km": b_km, "counts": {"total": total},
        "confidence": "high", "confidence_note": "CRSS 2023",
        "data_year": 2023, "source": "NHTSA CRSS",
    })


async def _seed_vmt(db, *, vehicle_type="passenger_car", region="USA", m_km=3_000_000_000):
    await db.vmt_statistics.insert_one({
        "region": region, "vehicle_type": vehicle_type, "m_km": m_km,
    })


async def _seed_ra(db, sid, *, hazard_id="H001", scenario_id="s1",
                   severity="S2", crash_type=None, ac=None, **fields) -> str:
    oid = ObjectId()
    doc = {
        "_id": oid, "hara_study_id": sid, "hazard_id": hazard_id,
        "scenario_id": scenario_id, "severity": severity,
        "hazardous_event": "rear-end collision", "not_applicable": False,
        "is_generated": True, "status": "in_progress",
        "comments": [], "change_log": [],
    }
    if crash_type is not None:
        doc["crash_type"] = crash_type
    if ac is not None:
        doc["ac"] = ac
    doc.update(fields)
    await db.hara_risk_assessments.insert_one(doc)
    return str(oid)


def _expected_formula(b_km, y, alpha=_ALPHA):
    ah = 1.0 / (b_km * y)
    t = round(-math.log(1 - alpha) / ah)
    return ah, t


# =============================================================================
# STATISTICS BASELINE
# =============================================================================

async def test_baseline_happy_path(client, db):
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="rear_end",
                           b_km=1_000_000, total=5000)
    await _seed_vmt(db, vehicle_type="passenger_car", m_km=3_000_000_000)
    resp = await client.get(
        f"{STATS}/statistics/baseline"
        f"?vehicle_type=passenger_car&hazard_category=rear_end&region=USA")
    assert resp.status_code == 200
    data = resp.json()
    assert data["vehicleType"] == "passenger_car"
    assert data["hazardCategory"] == "rear_end"
    assert data["B_km"] == 1_000_000
    assert data["A_total"] == 5000
    assert data["M_km"] == 3_000_000_000


async def test_baseline_422_unsupported_category(client, db):
    resp = await client.get(
        f"{STATS}/statistics/baseline"
        f"?vehicle_type=passenger_car&hazard_category=not_a_type&region=USA")
    assert resp.status_code == 422


async def test_baseline_404_no_data(client, db):
    resp = await client.get(
        f"{STATS}/statistics/baseline"
        f"?vehicle_type=passenger_car&hazard_category=rollover&region=USA")
    assert resp.status_code == 404


async def test_baseline_maps_vehicle_type(client, db):
    """mid_size_truck maps to medium_truck before the stats query."""
    await _seed_crash_stat(db, vehicle_type="medium_truck", hazard_category="rear_end",
                           b_km=500_000, total=800)
    await _seed_vmt(db, vehicle_type="medium_truck", m_km=200_000_000)
    resp = await client.get(
        f"{STATS}/statistics/baseline"
        f"?vehicle_type=mid_size_truck&hazard_category=rear_end&region=USA")
    assert resp.status_code == 200
    assert resp.json()["B_km"] == 500_000


# =============================================================================
# GENERATE-AC-SINGLE
# =============================================================================

async def test_generate_ac_single_with_seeded_crash_type(client, db):
    """crash_type present on the assessment → no LLM. AC computed from stats."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="rear_end",
                           b_km=1_000_000, total=5000)
    aid = await _seed_ra(db, sid, severity="S2", crash_type="rear_end")

    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["crashType"] == "rear_end"
    # S2 → Y=10; B=1_000_000
    ah, t = _expected_formula(1_000_000, 10)
    assert data["ac"]["Y"] == 10
    assert data["ac"]["Y_system"] == 10
    assert data["ac"]["B_km"] == 1_000_000
    assert data["ac"]["T_km"] == t
    assert abs(data["ac"]["AH"] - ah) < 1e-15
    # Persisted
    ra = await db.hara_risk_assessments.find_one({"_id": ObjectId(aid)})
    assert ra["ac"]["T_km"] == t
    assert ra["crash_type_ai_suggested"] is False


async def test_generate_ac_single_suggests_crash_type_via_llm(client, db, anthropic):
    """No crash_type → the service asks Claude, which returns one; AC then computed."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="rear_end",
                           b_km=1_000_000, total=5000)
    aid = await _seed_ra(db, sid, severity="S1", crash_type=None)

    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"),
                  json_obj={"crash_type": "rear_end", "rationale": "front-to-rear impact"})

    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["crashType"] == "rear_end"
    assert data["crashTypeAiSuggested"] is True
    # S1 → Y=5
    assert data["ac"]["Y"] == 5


async def test_generate_ac_single_400_non_sotif(client, db):
    sid = await _seed_study(db, study_type="iso26262")
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 400


async def test_generate_ac_single_404_missing_study(client, db):
    aid = str(ObjectId())
    resp = await client.post(
        f"{BASE}/{ObjectId()}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 404


async def test_generate_ac_single_400_not_applicable(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end", not_applicable=True)
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 400


async def test_generate_ac_single_422_no_vehicle_type(client, db):
    sid = await _seed_study(db, study_type="sotif")   # no vehicle_info seeded
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 422


# =============================================================================
# UPDATE CRASH TYPE
# =============================================================================

async def test_update_crash_type_recomputes(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="pedestrian",
                           b_km=250_000, total=1200)
    aid = await _seed_ra(db, sid, severity="S3", crash_type="rear_end",
                         ac={"B_km": 1_000_000, "Y": 20, "alpha": _ALPHA})

    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/crash-type",
        json={"projectId": "P1", "updatedBy": "u", "crashType": "pedestrian"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["crashType"] == "pedestrian"
    # S3 → Y stays 20 (preserved from existing_ac); B now 250_000
    ah, t = _expected_formula(250_000, 20)
    assert data["ac"]["B_km"] == 250_000
    assert data["ac"]["T_km"] == t


async def test_update_crash_type_422_unsupported(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/crash-type",
        json={"projectId": "P1", "updatedBy": "u", "crashType": "not_a_type"},
    )
    assert resp.status_code == 422


# =============================================================================
# UPDATE Y / ALPHA
# =============================================================================

async def test_update_y_recomputes(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, severity="S2", crash_type="rear_end",
                         ac={"B_km": 1_000_000, "Y": 10, "alpha": _ALPHA})
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/ac-y",
        json={"projectId": "P1", "updatedBy": "u", "Y": 20},
    )
    assert resp.status_code == 200
    ah, t = _expected_formula(1_000_000, 20)
    assert resp.json()["ac"]["Y"] == 20
    assert resp.json()["ac"]["T_km"] == t


async def test_update_y_422_no_ac_yet(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end")   # no ac subdoc
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/ac-y",
        json={"projectId": "P1", "updatedBy": "u", "Y": 20},
    )
    assert resp.status_code == 422


async def test_update_alpha_recomputes(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, severity="S2", crash_type="rear_end",
                         ac={"B_km": 1_000_000, "Y": 10, "alpha": _ALPHA})
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/ac-alpha",
        json={"projectId": "P1", "updatedBy": "u", "alpha": 0.99},
    )
    assert resp.status_code == 200
    t = round(-math.log(1 - 0.99) / (1.0 / (1_000_000 * 10)))
    assert resp.json()["ac"]["alpha"] == 0.99
    assert resp.json()["ac"]["T_km"] == t


async def test_update_alpha_422_no_ac_yet(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/ac-alpha",
        json={"projectId": "P1", "updatedBy": "u", "alpha": 0.99},
    )
    assert resp.status_code == 422


# =============================================================================
# GENERATE-AC-BULK (backfill)
# =============================================================================

async def test_generate_ac_bulk_backfill(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="rear_end",
                           b_km=1_000_000, total=5000)
    # Two eligible RAs (crash_type set, no ac) + one already-has-ac (skipped).
    await _seed_ra(db, sid, scenario_id="s1", severity="S2", crash_type="rear_end")
    await _seed_ra(db, sid, scenario_id="s2", severity="S1", crash_type="rear_end")
    await _seed_ra(db, sid, scenario_id="s3", severity="S2", crash_type="rear_end",
                   ac={"B_km": 1, "Y": 1, "alpha": _ALPHA})

    resp = await client.post(
        f"{BASE}/{sid}/generate-ac-bulk",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2        # only the two without ac
    assert data["generated"] == 2


async def test_generate_ac_bulk_all_have_ac(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    await _seed_ra(db, sid, crash_type="rear_end", ac={"B_km": 1, "Y": 1, "alpha": _ALPHA})
    resp = await client.post(
        f"{BASE}/{sid}/generate-ac-bulk",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 200
    assert resp.json()["generated"] == 0


# =============================================================================
# REGENERATE-STATEMENT — CONFIRMED BUG (missing service method)
# =============================================================================

async def test_regenerate_statement_raises_attributeerror(client, db):
    """Companion characterization: the router calls svc.regenerate_statement,
    which does not exist on AcceptanceCriteriaService (statement generation was
    removed). The AttributeError surfaces as a raised exception under
    ASGITransport."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    with pytest.raises(AttributeError):
        await client.post(
            f"{BASE}/{sid}/risk-assessments/{aid}/regenerate-statement",
            json={"projectId": "P1", "requestedBy": "u"},
        )


@pytest.mark.xfail(
    strict=True,
    reason="regenerate_statement route calls svc.regenerate_statement, which was "
           "removed from AcceptanceCriteriaService — raises AttributeError, never 200.",
)
async def test_regenerate_statement_should_succeed(client, db):
    """Intended contract: regenerate the AC statement → 200."""
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end",
                         ac={"B_km": 1_000_000, "Y": 10, "alpha": _ALPHA})
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/regenerate-statement",
        json={"projectId": "P1", "requestedBy": "u"},
    )
    assert resp.status_code == 200
    
# =============================================================================
# COVERAGE-LIFT — StatisticsRepository unmapped-vehicle-type arms + get_all
# =============================================================================

from app.repos.statistics_repo import StatisticsRepository


async def test_stats_repo_unmapped_vehicle_type_returns_none(db):
    """A vehicle_type with no mapping entry → get_baseline/get_vmt return None
    (and get_all returns []) without querying."""
    repo = StatisticsRepository(db)
    assert await repo.get_baseline("nonexistent_type", "rear_end") is None
    assert await repo.get_vmt("nonexistent_type") is None
    assert await repo.get_all_crash_stats_for_vehicle("nonexistent_type") == []


async def test_stats_repo_get_all_crash_stats(db):
    """get_all_crash_stats_for_vehicle returns every seeded crash_statistics doc
    for a (mapped) vehicle type."""
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="rear_end")
    await _seed_crash_stat(db, vehicle_type="passenger_car", hazard_category="pedestrian")
    await _seed_crash_stat(db, vehicle_type="medium_truck", hazard_category="rear_end")

    repo = StatisticsRepository(db)
    rows = await repo.get_all_crash_stats_for_vehicle("passenger_car")
    cats = {r["hazard_category"] for r in rows}
    assert cats == {"rear_end", "pedestrian"}   # only passenger_car, both categories


async def test_stats_repo_map_vehicle_type(db):
    """map_vehicle_type translates SLIKWORKS labels to stats-DB labels."""
    repo = StatisticsRepository(db)
    assert repo.map_vehicle_type("mid_size_truck") == "medium_truck"
    assert repo.map_vehicle_type("passenger_car") == "passenger_car"
    assert repo.map_vehicle_type("nonexistent_type") is None
    
# =============================================================================
# COVERAGE-LIFT — AcceptanceCriteriaService guard + error arms (direct + HTTP)
# =============================================================================

import pytest as _pytest
from fastapi import HTTPException as _HTTPExc

from app.services.acceptance_criteria_service import AcceptanceCriteriaService as _ACSvc


# A. _suggest_crash_type — empty hazardous_event → None (no LLM call)
async def test_suggest_crash_type_empty_event_returns_none(db):
    sid = await _seed_study(db, study_type="sotif")
    svc = _ACSvc(db)
    assert await svc._suggest_crash_type(client=object(),
                                         assessment={"hazardous_event": "  "}) is None


# A2. _suggest_crash_type — LLM returns unsupported ct → None
async def test_suggest_crash_type_unsupported_returns_none(db, anthropic):
    sid = await _seed_study(db, study_type="sotif")
    svc = _ACSvc(db)
    client = svc._get_client()
    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"),
                  json_obj={"crash_type": "not_a_real_type", "rationale": "x"})
    out = await svc._suggest_crash_type(client, {
        "hazardous_event": "some event", "hara_study_id": sid, "hazard_id": "H001"})
    assert out is None    # ct not in SUPPORTED_HAZARD_CATEGORIES


# A3. _suggest_crash_type — malformed JSON → except arm → None
async def test_suggest_crash_type_malformed_returns_none(db, anthropic):
    sid = await _seed_study(db, study_type="sotif")
    svc = _ACSvc(db)
    client = svc._get_client()
    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"), text="not json")
    out = await svc._suggest_crash_type(client, {
        "_id": ObjectId(), "hazardous_event": "some event",
        "hara_study_id": sid, "hazard_id": "H001"})
    assert out is None


# B. _build_ac guards — no severity / bad severity / no stats → None
async def test_build_ac_returns_none_without_severity(db):
    svc = _ACSvc(db)
    assert await svc._build_ac({"severity": None, "crash_type": "rear_end"},
                               "passenger_car") is None


async def test_build_ac_returns_none_bad_severity(db):
    svc = _ACSvc(db)
    # severity not in _S_TO_Y
    assert await svc._build_ac({"severity": "S9", "crash_type": "rear_end"},
                               "passenger_car") is None


async def test_build_ac_returns_none_no_stats(db):
    svc = _ACSvc(db)
    # valid severity + crash_type but no crash_statistics seeded → no baseline
    assert await svc._build_ac({"severity": "S2", "crash_type": "rear_end"},
                               "passenger_car") is None


# C. generate_ac_for_single — suggest returns None → 422
async def test_generate_ac_single_422_no_crash_type(client, db, anthropic):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    aid = await _seed_ra(db, sid, severity="S2", crash_type=None)
    # LLM returns an unsupported type → suggest → None → 422 "could not determine".
    anthropic.add(anthropic.system_contains("expert ISO 21448 SOTIF"),
                  json_obj={"crash_type": "bogus", "rationale": "x"})
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"})
    assert resp.status_code == 422


# C2. generate_ac_for_single — crash_type set but no stats → _build_ac None → 422
async def test_generate_ac_single_422_no_stats(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    # crash_type present, but NO crash_statistics seeded → _build_ac returns None.
    aid = await _seed_ra(db, sid, severity="S2", crash_type="rear_end")
    resp = await client.post(
        f"{BASE}/{sid}/risk-assessments/{aid}/generate-ac-single",
        json={"projectId": "P1", "requestedBy": "u"})
    assert resp.status_code == 422


# D. update_crash_type — no vehicle_type → 422
async def test_update_crash_type_422_no_vehicle_type(client, db):
    sid = await _seed_study(db, study_type="sotif")   # no vehicle_info seeded
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/crash-type",
        json={"projectId": "P1", "updatedBy": "u", "crashType": "pedestrian"})
    assert resp.status_code == 422


# D2. update_crash_type — supported type but no stats → 422
async def test_update_crash_type_422_no_stats(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid, vehicle_type="passenger_car")
    aid = await _seed_ra(db, sid, crash_type="rear_end")
    # pedestrian is supported, but no pedestrian stats seeded → 422 no-baseline.
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/crash-type",
        json={"projectId": "P1", "updatedBy": "u", "crashType": "pedestrian"})
    assert resp.status_code == 422


# E. update_y Y<1 → 422 ; update_alpha out-of-range → 422
async def test_update_y_422_below_one(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end",
                         ac={"B_km": 1_000_000, "Y": 10, "alpha": _ALPHA})
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/ac-y",
        json={"projectId": "P1", "updatedBy": "u", "Y": 0})
    assert resp.status_code == 422


async def test_update_alpha_422_out_of_range(client, db):
    sid = await _seed_study(db, study_type="sotif")
    await _seed_vehicle_info(db, sid)
    aid = await _seed_ra(db, sid, crash_type="rear_end",
                         ac={"B_km": 1_000_000, "Y": 10, "alpha": _ALPHA})
    resp = await client.patch(
        f"{BASE}/{sid}/risk-assessments/{aid}/ac-alpha",
        json={"projectId": "P1", "updatedBy": "u", "alpha": 1.5})   # not 0<α<1
    assert resp.status_code == 422


# F. generate_ac_for_assessment_ids — skip arms (na / no-he / no-stats / doc-None)
async def test_pass2_skips_ineligible_rows(db):
    """Pass-2 _safe skips: not_applicable, missing hazardous_event/severity, and
    a missing doc id — all counted as failed, none crash."""
    sid = await _seed_study(db, study_type="sotif")
    svc = _ACSvc(db)
    na  = await _seed_ra(db, sid, scenario_id="s1", crash_type="rear_end",
                         not_applicable=True)
    nohe = await _seed_ra(db, sid, scenario_id="s2", crash_type="rear_end",
                          hazardous_event=None)
    ghost = str(ObjectId())   # no such doc
    gen, failed = await svc.generate_ac_for_assessment_ids(
        assessment_ids=[na, nohe, ghost], hara_study_id=sid,
        vehicle_type="passenger_car")
    assert gen == 0
    assert failed == 3


async def test_pass2_empty_ids_returns_zero(db):
    svc = _ACSvc(db)
    assert await svc.generate_ac_for_assessment_ids(
        assessment_ids=[], hara_study_id="x", vehicle_type="passenger_car") == (0, 0)


# G. generate_ac_bulk_backfill — no vehicle_type → 422
async def test_bulk_backfill_422_no_vehicle_type(client, db):
    sid = await _seed_study(db, study_type="sotif")   # no vehicle_info
    resp = await client.post(
        f"{BASE}/{sid}/generate-ac-bulk",
        json={"projectId": "P1", "requestedBy": "u"})
    assert resp.status_code == 422