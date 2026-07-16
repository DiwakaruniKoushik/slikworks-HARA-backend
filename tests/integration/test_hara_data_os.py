# tests/integration/test_hara_data_os.py
"""
Integration tests for the operating-scenarios half of app/api/v1/hara_data.py
(mounted at /api/v1/hara). Hazards / HAZOP-import are covered in
test_hara_data_hazards.py.

Pinned against source:
  * create_scenarios_bulk enforces the risk axis by study_type: iso12100 studies
    require `frequency` (F1/F2); everything else requires `exposure` (E0-E4).
    Missing the required axis → 422 (enforced at the write boundary, not the model).
  * operating_scenario_id is a user-facing field (e.g. "OS-1"); the Mongo _id is
    separate and is what the {scenario_id} route param carries.
  * DELETE /operating-scenarios/seeded removes only upload_method=="manual" rows
    and is declared before /{scenario_id} so the static path wins.
  * scenario delete cascades: remove_os_from_all_mappings + RA delete_by_scenario,
    both keyed on the Mongo _id.
  * excel guard: filename must end .xlsx/.xls → else 400.
  * image guard: content_type must start image/ → else 400 (process_image is the
    sync-LLM path via HaraImageProcessor).
  * exposure-change on update recomputes ASIL on linked risk assessments; the
    stored value is the display form ("ASIL D"), not the bare band ("D").
  * create_scenarios_bulk persists source_batch_id / source_type / chunk_video_key
    from each SCENARIO ITEM; the request-level sourceBatchId/sourceType go only
    into webhook metadata.

Seed note: hara_operating_scenarios stores created_at/updated_at as datetime
objects (unlike hara_studies which uses ISO strings) — but we create scenarios
through the API, so the service writes the correct types itself.
"""

import io

from bson import ObjectId
import openpyxl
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


def _scenario(osid="OS-1", exposure="E3", **extra):
    body = {
        "operatingScenarioId": osid,
        "type": "highway",
        "scenario": "vehicle cruising at highway speed",
        "exposure": exposure,
        "exposureRationale": "common driving condition",
    }
    body.update(extra)
    return body


async def _add_manual(client, sid, *scenarios) -> dict:
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/manual",
        json={"projectId": "P1", "uploadedBy": "u@x.com",
              "scenarios": list(scenarios) or [_scenario()]},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _xlsx(header, rows) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(header)
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# =============================================================================
# MANUAL CREATE
# =============================================================================

async def test_manual_create(client, db):
    sid = await _seed_study(db)
    body = await _add_manual(client, sid, _scenario("OS-1"), _scenario("OS-2"))
    assert body["dataType"] == "operating_scenarios"
    assert body["count"] == 2
    osids = {i["operatingScenarioId"] for i in body["items"]}
    assert osids == {"OS-1", "OS-2"}


async def test_manual_create_persists(client, db):
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1"))
    docs = await db.hara_operating_scenarios.find({"hara_study_id": sid}).to_list(None)
    assert len(docs) == 1
    assert docs[0]["operating_scenario_id"] == "OS-1"
    assert docs[0]["exposure"] == "E3"
    assert docs[0]["upload_method"] == "manual"


async def test_iso26262_requires_exposure(client, db):
    """A non-iso12100 study rejects a scenario with no exposure → 422."""
    sid = await _seed_study(db, study_type="iso26262")
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/manual",
        json={"projectId": "P1", "uploadedBy": "u",
              "scenarios": [_scenario("OS-1", exposure=None)]},
    )
    assert resp.status_code == 422


async def test_sotif_requires_exposure(client, db):
    sid = await _seed_study(db, study_type="sotif")
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/manual",
        json={"projectId": "P1", "uploadedBy": "u",
              "scenarios": [_scenario("OS-1", exposure=None)]},
    )
    assert resp.status_code == 422


# =============================================================================
# LIFECYCLE TASKS (ISO 12100 — frequency instead of exposure)
# =============================================================================

async def test_lifecycle_manual_requires_frequency(client, db):
    """An iso12100 study rejects a task with no frequency → 422."""
    sid = await _seed_study(db, study_type="iso12100")
    resp = await client.post(
        f"{BASE}/{sid}/lifecycle-tasks/manual",
        json={"projectId": "P1", "uploadedBy": "u",
              "tasks": [{"operatingScenarioId": "T-1", "type": "maintenance",
                         "scenario": "operator cleans blade"}]},   # no frequency
    )
    assert resp.status_code == 422


async def test_lifecycle_manual_with_frequency(client, db):
    sid = await _seed_study(db, study_type="iso12100")
    resp = await client.post(
        f"{BASE}/{sid}/lifecycle-tasks/manual",
        json={"projectId": "P1", "uploadedBy": "u",
              "tasks": [{"operatingScenarioId": "T-1", "type": "maintenance",
                         "scenario": "operator cleans blade", "frequency": "F2",
                         "frequencyRationale": "daily task"}]},
    )
    assert resp.status_code == 201
    doc = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    assert doc["frequency"] == "F2"
    assert doc["exposure"] is None


# =============================================================================
# EXCEL UPLOAD
# =============================================================================

async def test_excel_upload(client, db):
    sid = await _seed_study(db)
    xlsx = _xlsx(
        ["operating_scenario_id", "type", "scenario", "exposure", "exposure_rationale"],
        [
            ["OS-1", "highway", "cruising", "E3", "common"],
            ["OS-2", "urban", "intersection", "E4", "very common"],
        ],
    )
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/excel",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.xlsx", xlsx,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 2


async def test_excel_rejects_bad_exposure(client, db):
    sid = await _seed_study(db)
    xlsx = _xlsx(
        ["operating_scenario_id", "type", "scenario", "exposure", "exposure_rationale"],
        [["OS-1", "highway", "cruising", "E9", "bad"]],
    )
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/excel",
        data={"project_id": "P1", "uploaded_by": "u"},
        files={"file": ("os.xlsx", xlsx,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 422


async def test_excel_missing_columns(client, db):
    sid = await _seed_study(db)
    xlsx = _xlsx(["operating_scenario_id", "type"], [["OS-1", "highway"]])
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/excel",
        data={"project_id": "P1", "uploaded_by": "u"},
        files={"file": ("os.xlsx", xlsx,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 422


async def test_excel_rejects_non_xlsx(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/excel",
        data={"project_id": "P1", "uploaded_by": "u"},
        files={"file": ("os.csv", b"not excel", "text/csv")},
    )
    assert resp.status_code == 400


# =============================================================================
# IMAGE UPLOAD (sync-LLM via HaraImageProcessor.process_image)
# =============================================================================

async def test_image_upload(client, db, anthropic):
    """process_image asks Claude for the scenario rows; the sync fake returns a
    JSON array of scenario objects, which the service bulk-creates."""
    import json
    anthropic.add(
        lambda kw: True,
        text=json.dumps([
            {"operating_scenario_id": "OS-1", "type": "highway",
             "scenario": "cruising", "exposure": "E3", "exposure_rationale": "common"},
        ]),
    )
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 1
    doc = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    assert doc["operating_scenario_id"] == "OS-1"
    assert doc["upload_method"] == "image"


async def test_image_rejects_non_image(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u"},
        files={"file": ("os.txt", b"nope", "text/plain")},
    )
    assert resp.status_code == 400


# =============================================================================
# IMPORT FROM BATCH
# =============================================================================

async def test_import_from_batch(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/operating-scenarios/import-from-batch",
        json={
            "projectId": "P1", "uploadedBy": "u@x.com",
            "sourceBatchId": "batch-123", "sourceType": "video",
            "scenarios": [_scenario(
                "OS-1",
                sourceBatchId="batch-123",
                sourceType="video",
                chunkVideoKey="r2/clip.mp4",
            )],
        },
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 1
    doc = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    assert doc["upload_method"] == "scenario_import"
    # Per-item source fields are what create_scenarios_bulk persists; the
    # request-level sourceBatchId/sourceType flow only into webhook metadata.
    assert doc["source_batch_id"] == "batch-123"
    assert doc["source_type"] == "video"
    assert doc["chunk_video_key"] == "r2/clip.mp4"


# =============================================================================
# READ / UPDATE
# =============================================================================

async def test_get_scenarios(client, db):
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1"), _scenario("OS-2"))
    resp = await client.get(f"{BASE}/{sid}/operating-scenarios")
    assert resp.status_code == 200
    osids = {s["operatingScenarioId"] for s in resp.json()}
    assert osids == {"OS-1", "OS-2"}


async def test_update_scenario(client, db):
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1", exposure="E2"))
    doc = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    scenario_mongo_id = str(doc["_id"])

    resp = await client.patch(
        f"{BASE}/{sid}/operating-scenarios/{scenario_mongo_id}",
        json={"scenario": "updated description", "exposure": "E4"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenario"] == "updated description"
    assert data["exposure"] == "E4"


async def test_update_scenario_404(client, db):
    sid = await _seed_study(db)
    resp = await client.patch(
        f"{BASE}/{sid}/operating-scenarios/{ObjectId()}", json={"scenario": "x"}
    )
    assert resp.status_code == 404


async def test_update_scenario_recomputes_asil_on_exposure_change(client, db):
    """Changing a scenario's exposure updates ASIL on linked risk assessments.
    Seed one RA referencing the scenario; after the exposure change its ASIL
    should be recomputed. The stored value is the display form ("ASIL D")."""
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1", exposure="E1"))
    scen = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    scen_id = str(scen["_id"])

    # Minimal RA linked by scenario_id, with S/C that yield a computable ASIL.
    await db.hara_risk_assessments.insert_one({
        "hara_study_id": sid, "scenario_id": scen_id, "hazard_id": "H001",
        "severity": "S3", "controllability": "C3", "exposure": "E1",
        "asil": "A",
    })
    resp = await client.patch(
        f"{BASE}/{sid}/operating-scenarios/{scen_id}", json={"exposure": "E4"}
    )
    assert resp.status_code == 200
    ra = await db.hara_risk_assessments.find_one({"scenario_id": scen_id})
    # E4+S3+C3 is the max-risk corner → ASIL D (stored in display form "ASIL D")
    assert ra["asil"] == "ASIL D"


# =============================================================================
# DELETE
# =============================================================================

async def test_delete_scenario(client, db):
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1"))
    doc = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    scen_id = str(doc["_id"])
    resp = await client.delete(f"{BASE}/{sid}/operating-scenarios/{scen_id}")
    assert resp.status_code == 200
    assert resp.json()["success"] is True
    assert await db.hara_operating_scenarios.find_one({"_id": doc["_id"]}) is None


async def test_delete_scenario_404(client, db):
    sid = await _seed_study(db)
    resp = await client.delete(f"{BASE}/{sid}/operating-scenarios/{ObjectId()}")
    assert resp.status_code == 404


async def test_delete_scenario_cascades_risk_assessments(client, db):
    """Deleting a scenario removes RAs keyed on that scenario's Mongo _id."""
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1"))
    scen = await db.hara_operating_scenarios.find_one({"hara_study_id": sid})
    scen_id = str(scen["_id"])
    await db.hara_risk_assessments.insert_one({
        "hara_study_id": sid, "scenario_id": scen_id, "hazard_id": "H001",
    })
    await client.delete(f"{BASE}/{sid}/operating-scenarios/{scen_id}")
    assert await db.hara_risk_assessments.find_one({"scenario_id": scen_id}) is None


async def test_delete_seeded_only_removes_manual(client, db):
    """DELETE /operating-scenarios/seeded removes only upload_method=='manual'
    rows, leaving imported/excel scenarios intact. Also confirms 'seeded' is
    routed to the static path, not captured as a {scenario_id}."""
    sid = await _seed_study(db)
    await _add_manual(client, sid, _scenario("OS-1"))          # manual
    # An imported (non-manual) scenario:
    await client.post(
        f"{BASE}/{sid}/operating-scenarios/import-from-batch",
        json={"projectId": "P1", "uploadedBy": "u", "sourceBatchId": "b",
              "sourceType": "excel", "scenarios": [_scenario("OS-2")]},
    )
    resp = await client.delete(f"{BASE}/{sid}/operating-scenarios/seeded")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 1
    remaining = await db.hara_operating_scenarios.find({"hara_study_id": sid}).to_list(None)
    assert [r["operating_scenario_id"] for r in remaining] == ["OS-2"]


# =============================================================================
# invalidate seam
# =============================================================================

async def test_manual_flags_verified_study(client, db):
    sid = await _seed_study(db, verified=True)
    await _add_manual(client, sid, _scenario("OS-1"))
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc["needs_reverification"] is True
    
    
# =============================================================================
# COVERAGE-LIFT — HaraDataService operating-scenario arms (bulk, parse, CRUD)
# =============================================================================

import io as _io

import pandas as _pd
import pytest as _pytest
from bson import ObjectId as _OID
from fastapi import HTTPException as _HTTPExc

from app.services.hara_data_service import HaraDataService
from app.models.hara_data import OperatingScenarioCreate, OperatingScenarioUpdate


async def _mk_study(db, *, study_type="iso26262") -> str:
    sid = _OID()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": study_type,
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


def _os_item(**over):
    base = dict(operatingScenarioId="OS-1", type="highway", scenario="cruising",
                exposure="E4", exposureRationale="common")
    base.update(over)
    return OperatingScenarioCreate(**base)


def _xlsx_bytes(rows: list[dict]) -> bytes:
    buf = _io.BytesIO()
    _pd.DataFrame(rows).to_excel(buf, index=False)
    return buf.getvalue()


# ── create_scenarios_bulk ─────────────────────────────────────────────────────

async def test_bulk_iso26262_requires_exposure(db):
    sid = await _mk_study(db, study_type="iso26262")
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.create_scenarios_bulk(
            [_os_item(exposure=None, exposureRationale=None)],
            "manual", "u", "P1", sid)
    assert exc.value.status_code == 422


async def test_bulk_iso12100_requires_frequency(db):
    sid = await _mk_study(db, study_type="iso12100")
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.create_scenarios_bulk(
            [_os_item(exposure=None, exposureRationale=None, frequency=None)],
            "manual", "u", "P1", sid)
    assert exc.value.status_code == 422


async def test_bulk_happy_returns_camelcase_items(db):
    sid = await _mk_study(db, study_type="iso26262")
    svc = HaraDataService(db)
    resp = await svc.create_scenarios_bulk(
        [_os_item(operatingScenarioId="OS-1"), _os_item(operatingScenarioId="OS-2")],
        "manual", "u", "P1", sid)
    assert resp.count == 2
    assert {i["operatingScenarioId"] for i in resp.items} == {"OS-1", "OS-2"}


async def test_bulk_iso12100_happy_with_frequency(db):
    sid = await _mk_study(db, study_type="iso12100")
    svc = HaraDataService(db)
    resp = await svc.create_scenarios_bulk(
        [_os_item(operatingScenarioId="T-1", exposure=None, exposureRationale=None,
                  frequency="F2", frequencyRationale="continuous")],
        "manual", "u", "P1", sid)
    assert resp.count == 1


# ── update / delete scenario ──────────────────────────────────────────────────

async def test_update_scenario_404(db):
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.update_scenario(str(_OID()), OperatingScenarioUpdate(scenario="new"))
    assert exc.value.status_code == 404


async def test_update_scenario_happy(db):
    sid = await _mk_study(db)
    svc = HaraDataService(db)
    resp = await svc.create_scenarios_bulk([_os_item()], "manual", "u", "P1", sid)
    oid = resp.items[0]["id"]
    updated = await svc.update_scenario(oid, OperatingScenarioUpdate(scenario="revised"))
    assert updated.scenario == "revised"


async def test_update_scenario_noop_returns_current(db):
    """Empty update → repo short-circuits to get_by_id (no-change arm)."""
    sid = await _mk_study(db)
    svc = HaraDataService(db)
    resp = await svc.create_scenarios_bulk([_os_item()], "manual", "u", "P1", sid)
    oid = resp.items[0]["id"]
    updated = await svc.update_scenario(oid, OperatingScenarioUpdate())
    assert updated.id == oid


async def test_delete_scenario_404(db):
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.delete_scenario(str(_OID()), "some-study")
    assert exc.value.status_code == 404


async def test_delete_scenario_cascades(db):
    sid = await _mk_study(db)
    svc = HaraDataService(db)
    resp = await svc.create_scenarios_bulk([_os_item()], "manual", "u", "P1", sid)
    oid = resp.items[0]["id"]
    out = await svc.delete_scenario(oid, sid)
    assert out["success"] is True
    assert await db.hara_operating_scenarios.count_documents({"hara_study_id": sid}) == 0


# ── parse_scenarios_excel ─────────────────────────────────────────────────────

async def test_parse_scenarios_excel_happy(db):
    svc = HaraDataService(db)
    xlsx = _xlsx_bytes([
        {"id": "OS-1", "type": "highway", "scenario": "cruise",
         "exposure": "E4", "exposure_rationale": "common"},
        {"id": "OS-2", "type": "urban", "scenario": "stop-go",
         "exposure": "E3", "exposure_rationale": "frequent"},
    ])
    items = await svc.parse_scenarios_excel(xlsx)
    assert len(items) == 2
    assert items[0].operating_scenario_id == "OS-1"
    assert items[0].exposure == "E4"


async def test_parse_scenarios_excel_missing_columns(db):
    svc = HaraDataService(db)
    xlsx = _xlsx_bytes([{"id": "OS-1", "type": "highway"}])   # missing scenario/exposure/...
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_scenarios_excel(xlsx)
    assert exc.value.status_code == 422


async def test_parse_scenarios_excel_bad_exposure(db):
    svc = HaraDataService(db)
    xlsx = _xlsx_bytes([
        {"id": "OS-1", "type": "highway", "scenario": "cruise",
         "exposure": "E9", "exposure_rationale": "bad"},
    ])
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_scenarios_excel(xlsx)
    assert exc.value.status_code == 422


async def test_parse_scenarios_excel_unreadable(db):
    svc = HaraDataService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_scenarios_excel(b"not an excel file")
    assert exc.value.status_code == 400


# ── parse_lifecycle_tasks_excel (ISO 12100) ───────────────────────────────────

async def test_parse_lifecycle_excel_happy(db):
    svc = HaraDataService(db)
    xlsx = _xlsx_bytes([
        {"task_id": "T-1", "task_type": "maintenance", "task": "replace filter",
         "frequency": "F2", "frequency_rationale": "monthly"},
    ])
    items = await svc.parse_lifecycle_tasks_excel(xlsx)
    assert len(items) == 1
    assert items[0].frequency == "F2"
    assert items[0].operating_scenario_id == "T-1"


async def test_parse_lifecycle_excel_bad_frequency(db):
    svc = HaraDataService(db)
    xlsx = _xlsx_bytes([
        {"task_id": "T-1", "task_type": "maintenance", "task": "x", "frequency": "F9"},
    ])
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_lifecycle_tasks_excel(xlsx)
    assert exc.value.status_code == 422


async def test_parse_lifecycle_excel_missing_columns(db):
    svc = HaraDataService(db)
    xlsx = _xlsx_bytes([{"task_id": "T-1", "task_type": "maintenance"}])
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_lifecycle_tasks_excel(xlsx)
    assert exc.value.status_code == 422
    
# =============================================================================
# COVERAGE-LIFT — OperatingScenarioRepository direct methods
# =============================================================================

from app.repos.hara_data_repo import OperatingScenarioRepository as _OSRepo


def _os_doc(sid, *, osid="OS-1"):
    return {
        "project_id": "P1", "hara_study_id": sid,
        "operating_scenario_id": osid, "type": "highway", "scenario": "cruise",
        "exposure": "E4", "exposure_rationale": "common",
        "upload_method": "manual", "uploaded_by": "u",
    }


async def test_os_repo_get_by_scenario_id_found_and_none(db):
    sid = await _mk_study(db)
    repo = _OSRepo(db)
    await repo.create(_os_doc(sid, osid="OS-7"))
    found = await repo.get_by_scenario_id(sid, "OS-7")
    assert found is not None
    assert found.operating_scenario_id == "OS-7"
    assert await repo.get_by_scenario_id(sid, "OS-NOPE") is None


async def test_os_repo_create_single(db):
    sid = await _mk_study(db)
    repo = _OSRepo(db)
    created = await repo.create(_os_doc(sid, osid="OS-9"))
    assert created.id is not None
    assert created.operating_scenario_id == "OS-9"


async def test_os_repo_delete_by_study(db):
    sid = await _mk_study(db)
    repo = _OSRepo(db)
    await repo.create(_os_doc(sid, osid="OS-1"))
    await repo.create(_os_doc(sid, osid="OS-2"))
    n = await repo.delete_by_study(sid)
    assert n == 2
    assert await repo.get_by_study(sid) == []
    
# =============================================================================
# COVERAGE-LIFT — lifecycle-tasks EXCEL + IMAGE upload routes (hara_data.py)
# =============================================================================

import io as _io2
import json as _json2

import openpyxl as _openpyxl2
from bson import ObjectId as _OID2

_LC_BASE = "/api/v1/hara"


def _lifecycle_xlsx() -> bytes:
    """An xlsx whose columns match parse_lifecycle_tasks_excel's expected schema."""
    wb = _openpyxl2.Workbook()
    ws = wb.active
    ws.append(["task_id", "task_type", "task", "frequency", "frequency_rationale"])
    ws.append(["T-1", "maintenance", "replace filter", "F2", "monthly"])
    ws.append(["T-2", "cleaning", "wipe sensor", "F1", "rarely"])
    buf = _io2.BytesIO()
    wb.save(buf)
    return buf.getvalue()


async def _mk_iso12100_study(db) -> str:
    sid = _OID2()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": "iso12100",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


# ── lifecycle-tasks EXCEL route ────────────────────────────────────────────────

async def test_lifecycle_excel_happy(client, db):
    sid = await _mk_iso12100_study(db)
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/excel",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("tasks.xlsx", _lifecycle_xlsx(),
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["count"] == 2
    rows = await db.hara_operating_scenarios.find(
        {"hara_study_id": sid, "upload_method": "lifecycle_excel"}).to_list(None)
    assert {r["operating_scenario_id"] for r in rows} == {"T-1", "T-2"}


async def test_lifecycle_excel_rejects_non_xlsx(client, db):
    sid = await _mk_iso12100_study(db)
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/excel",
        data={"project_id": "P1", "uploaded_by": "u"},
        files={"file": ("tasks.txt", b"not excel", "text/plain")},
    )
    assert resp.status_code == 400


# ── lifecycle-tasks IMAGE route ────────────────────────────────────────────────

async def test_lifecycle_image_rejects_non_image(client, db):
    """content_type not image/* and not application/pdf → 400 (before processor)."""
    sid = await _mk_iso12100_study(db)
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u"},
        files={"file": ("tasks.txt", b"nope", "text/plain")},
    )
    assert resp.status_code == 400


async def test_lifecycle_image_happy(client, db, anthropic):
    """Image upload → HaraImageProcessor.process_lifecycle_image runs against the
    sync fake vision client (returns a JSON task array) → create_scenarios_bulk."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"), text=_json2.dumps([
        {"operating_scenario_id": "L001", "type": "maintenance",
         "scenario": "grease bearings", "frequency": "F2",
         "frequency_rationale": "weekly"},
        {"operating_scenario_id": "L002", "type": "cleaning",
         "scenario": "clear debris", "frequency": "F1",
         "frequency_rationale": "occasional"},
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("tasks.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["count"] == 2
    rows = await db.hara_operating_scenarios.find(
        {"hara_study_id": sid, "upload_method": "lifecycle_image"}).to_list(None)
    assert {r["operating_scenario_id"] for r in rows} == {"L001", "L002"}
    

# =============================================================================
# COVERAGE-LIFT — process_image rejection arms via OS-image route (158, 167)
# =============================================================================

async def _mk_iso26262_study(db) -> str:
    sid = _OID2()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": "iso26262",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


async def test_os_image_400_no_valid_rows(client, db, anthropic):
    """Every extracted row has an invalid exposure → all skipped → items empty →
    process_image raises 400 'could not find any valid rows' (with Skipped detail)."""
    sid = await _mk_iso26262_study(db)
    anthropic.add(anthropic.user_contains("operating scenarios"), text=_json2.dumps([
        {"operating_scenario_id": "OS1", "type": "Highway",
         "scenario": "cruising", "exposure": "E9"},   # E9 invalid → skipped
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400


async def test_os_image_400_duplicate_ids(client, db, anthropic):
    """Two valid rows share one operating_scenario_id → duplicate-id 400."""
    sid = await _mk_iso26262_study(db)
    anthropic.add(anthropic.user_contains("operating scenarios"), text=_json2.dumps([
        {"operating_scenario_id": "OS1", "type": "Highway",
         "scenario": "cruising", "exposure": "E4"},
        {"operating_scenario_id": "OS1", "type": "Urban",
         "scenario": "parking", "exposure": "E3"},   # same id → duplicate
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400
    
# ── process_image: JSON-not-array (114), non-dict-row skip (124),
#    missing-required-fields 400 (134) ──────────────────────────────────────────

async def test_os_image_422_not_a_json_array(client, db, anthropic):
    """Vision returns a JSON OBJECT (not a list) → 422 'not a JSON array'."""
    sid = await _mk_iso26262_study(db)
    anthropic.add(anthropic.user_contains("operating scenarios"),
                  text=_json2.dumps({"oops": "object not array"}))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 422


async def test_os_image_skips_non_dict_row_then_400(client, db, anthropic):
    """A non-dict element in the array is skipped (124). If it's the only element,
    items stays empty → 400 no-valid-rows. Exercises the `continue` on line 124."""
    sid = await _mk_iso26262_study(db)
    anthropic.add(anthropic.user_contains("operating scenarios"),
                  text=_json2.dumps(["not-a-dict", 123]))   # both non-dict → skipped
    resp = await client.post(
        f"{_LC_BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400   # non-dict skipped → empty → no-valid-rows 400


async def test_os_image_400_missing_required_fields(client, db, anthropic):
    """A dict row missing type/scenario → 400 'missing required fields' (134)."""
    sid = await _mk_iso26262_study(db)
    anthropic.add(anthropic.user_contains("operating scenarios"), text=_json2.dumps([
        {"operating_scenario_id": "OS1", "type": "", "scenario": "", "exposure": "E4"},
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400
    
# ── process_lifecycle_image validation arms (271, 278, 286, 291, 302) ──────────

async def test_lifecycle_image_422_not_a_json_array(client, db, anthropic):
    """Vision returns a JSON object (not a list) → 422 'not a JSON array' (271)."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"),
                  text=_json2.dumps({"oops": "object"}))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("t.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 422


async def test_lifecycle_image_skips_non_dict_row_then_400(client, db, anthropic):
    """Non-dict elements skipped (278); all-skipped → empty → no-rows 400 (302)."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"),
                  text=_json2.dumps(["not-a-dict", 99]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("t.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400


async def test_lifecycle_image_400_missing_required_fields(client, db, anthropic):
    """A dict row missing type/task → 400 'missing required fields' (286)."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"), text=_json2.dumps([
        {"operating_scenario_id": "T1", "type": "", "scenario": "", "frequency": "F1"},
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("t.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400


async def test_lifecycle_image_defaults_unknown_frequency_to_f2(client, db, anthropic):
    """A valid row with an out-of-set frequency ('F9') → defaulted to F2 (291),
    row still created → 201."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"), text=_json2.dumps([
        {"operating_scenario_id": "T1", "type": "maintenance",
         "scenario": "grease bearings", "frequency": "F9",   # invalid → F2
         "frequency_rationale": "weekly"},
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("t.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["count"] == 1
    row = await db.hara_operating_scenarios.find_one(
        {"hara_study_id": sid, "operating_scenario_id": "T1"})
    assert row["frequency"] == "F2"   # defaulted from F9
    
# ── _media_block PDF branch (54) via lifecycle-image PDF upload ────────────────

async def test_lifecycle_image_accepts_pdf(client, db, anthropic):
    """A PDF upload (content_type application/pdf) is allowed by the route guard
    and routed through _media_block's document branch → tasks extracted → 201."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"), text=_json2.dumps([
        {"operating_scenario_id": "T1", "type": "maintenance",
         "scenario": "grease bearings", "frequency": "F2",
         "frequency_rationale": "weekly"},
    ]))
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("t.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["count"] == 1


# ── malformed-JSON 422: process_image + process_lifecycle_image ────────────────

async def test_os_image_422_malformed_json(client, db, anthropic):
    """OS-image vision returns non-JSON text → JSONDecodeError → 422."""
    sid = await _mk_iso26262_study(db)
    anthropic.add(anthropic.user_contains("operating scenarios"), text="not json at all")
    resp = await client.post(
        f"{_LC_BASE}/{sid}/operating-scenarios/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("os.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 422


async def test_lifecycle_image_422_malformed_json(client, db, anthropic):
    """Lifecycle-image vision returns non-JSON text → JSONDecodeError → 422."""
    sid = await _mk_iso12100_study(db)
    anthropic.add(anthropic.user_contains("lifecycle tasks"), text="totally not json")
    resp = await client.post(
        f"{_LC_BASE}/{sid}/lifecycle-tasks/image",
        data={"project_id": "P1", "uploaded_by": "u@x.com"},
        files={"file": ("t.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 422