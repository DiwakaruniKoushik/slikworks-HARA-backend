# tests/integration/test_machine_info.py
"""
Integration tests for app/api/v1/machine_info.py (prefix /api/v1/machine-info) —
ISO 12100 categorized "Machine Information" assumptions.

Unlike vehicle_info, these endpoints:
  * are NOT subject to BUG-vehicle-info-1 — add_assumption's upsert seeds
    created_at via $setOnInsert, and the service returns a plain dict (routes
    have no response_model), so the first-write path is safe.
  * assign assumption_id = str(ObjectId()) (no AS-NNN sequence).
  * require a `category` (MachineInfoCategory literal) — bad category → 422.
  * 404 on update/delete of a missing assumption_id (service raises), unlike
    vehicle_info's delete which returned 200 on a missing id.

Upload paths:
  * /json  → bulk_add_assumptions → BulkUploadResponse (count/items/dataType)
  * /excel → parse_descriptions_excel (real xlsx bytes) → bulk add
  * /image → HaraImageProcessor.extract_descriptions (sync LLM fake) → bulk add

invalidate_verification is exercised on both sides of its guard, same as
vehicle_info.
"""

import io

from bson import ObjectId
import openpyxl
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/machine-info"
Q = "project_id=P1&updated_by=u@x.com"
CAT = "machinery_description"   # a valid MachineInfoCategory


# =============================================================================
# Helpers
# =============================================================================

async def _seed_study(db, *, verified=False) -> str:
    sid = ObjectId()
    doc = {
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": "iso12100",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    }
    if verified:
        doc["last_verified_at"] = "2026-01-02T00:00:00"
        doc["needs_reverification"] = False
    await db.hara_studies.insert_one(doc)
    return str(sid)


def _xlsx(header, rows) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(header)
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


async def _add(client, sid, description, category=CAT) -> dict:
    resp = await client.post(
        f"{BASE}/{sid}/assumptions?{Q}",
        json={"description": description, "category": category},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


# =============================================================================
# READ
# =============================================================================

async def test_get_absent_returns_null(client, db):
    sid = await _seed_study(db)
    resp = await client.get(f"{BASE}/{sid}")
    assert resp.status_code == 200
    assert resp.json() is None


# =============================================================================
# ADD (first write is safe — no BUG-vehicle-info-1 here)
# =============================================================================

async def test_add_assumption_first_write_succeeds(client, db):
    sid = await _seed_study(db)
    body = await _add(client, sid, "operator uses machine daily")
    assert body["haraStudyId"] == sid
    assert len(body["assumptions"]) == 1
    a = body["assumptions"][0]
    assert a["description"] == "operator uses machine daily"
    assert a["category"] == CAT
    assert a["assumptionId"]   # str(ObjectId())


async def test_add_multiple_assumptions_accumulate(client, db):
    sid = await _seed_study(db)
    await _add(client, sid, "first")
    body = await _add(client, sid, "second", category="regulations_standards")
    descs = [a["description"] for a in body["assumptions"]]
    assert descs == ["first", "second"]
    cats = {a["category"] for a in body["assumptions"]}
    assert cats == {"machinery_description", "regulations_standards"}


async def test_add_rejects_invalid_category(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions?{Q}",
        json={"description": "x", "category": "not_a_category"},
    )
    assert resp.status_code == 422


async def test_add_rejects_empty_description(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions?{Q}", json={"description": "", "category": CAT}
    )
    assert resp.status_code == 422


# =============================================================================
# UPDATE
# =============================================================================

async def test_update_assumption_description_and_category(client, db):
    sid = await _seed_study(db)
    body = await _add(client, sid, "orig")
    aid = body["assumptions"][0]["assumptionId"]
    resp = await client.patch(
        f"{BASE}/{sid}/assumptions/{aid}?{Q}",
        json={"description": "edited", "category": "experience_of_use"},
    )
    assert resp.status_code == 200
    a = resp.json()["assumptions"][0]
    assert a["description"] == "edited"
    assert a["category"] == "experience_of_use"


async def test_update_assumption_404_when_missing(client, db):
    sid = await _seed_study(db)
    await _add(client, sid, "orig")
    resp = await client.patch(
        f"{BASE}/{sid}/assumptions/{ObjectId()}?{Q}", json={"description": "x"}
    )
    assert resp.status_code == 404


# =============================================================================
# DELETE (404 on missing — differs from vehicle_info)
# =============================================================================

async def test_delete_assumption(client, db):
    sid = await _seed_study(db)
    b1 = await _add(client, sid, "a")
    b2 = await _add(client, sid, "b")
    aid_a = b2["assumptions"][0]["assumptionId"]
    resp = await client.delete(f"{BASE}/{sid}/assumptions/{aid_a}?{Q}")
    assert resp.status_code == 200
    remaining = [a["description"] for a in resp.json()["assumptions"]]
    assert remaining == ["b"]


async def test_delete_assumption_404_when_missing(client, db):
    """Machine-info delete DOES 404 on a missing id (service raises), unlike
    vehicle_info's delete which returned 200."""
    sid = await _seed_study(db)
    await _add(client, sid, "a")
    resp = await client.delete(f"{BASE}/{sid}/assumptions/{ObjectId()}?{Q}")
    assert resp.status_code == 404


# =============================================================================
# JSON BULK UPLOAD
# =============================================================================

async def test_json_upload(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions/json",
        json={
            "project_id": "P1", "updated_by": "u@x.com", "category": CAT,
            "descriptions": ["one", "two", "three"],
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["count"] == 3
    assert data["dataType"] == "machine_assumptions"

    got = await client.get(f"{BASE}/{sid}")
    assert len(got.json()["assumptions"]) == 3


async def test_json_upload_rejects_bad_category(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions/json",
        json={"project_id": "P1", "updated_by": "u", "category": "bogus", "descriptions": ["x"]},
    )
    assert resp.status_code == 422


# =============================================================================
# EXCEL BULK UPLOAD (real xlsx bytes)
# =============================================================================

async def test_excel_upload(client, db):
    sid = await _seed_study(db)
    xlsx = _xlsx(["description"], [["limit one"], ["limit two"], [""], ["limit three"]])
    resp = await client.post(
        f"{BASE}/{sid}/assumptions/excel",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": CAT},
        files={"file": ("a.xlsx", xlsx,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["count"] == 3   # empty row dropped
    got = await client.get(f"{BASE}/{sid}")
    assert {a["description"] for a in got.json()["assumptions"]} == {
        "limit one", "limit two", "limit three"
    }


async def test_excel_upload_rejects_non_xlsx(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions/excel",
        data={"project_id": "P1", "updated_by": "u", "category": CAT},
        files={"file": ("a.txt", b"not excel", "text/plain")},
    )
    assert resp.status_code == 400


# =============================================================================
# IMAGE BULK UPLOAD (sync LLM fake → extract_descriptions)
# =============================================================================

async def test_image_upload(client, db, anthropic):
    """extract_descriptions asks Claude for a JSON array of strings; the sync fake
    returns one, and the service bulk-adds them."""
    import json
    anthropic.add(lambda kw: True, text=json.dumps(["desc A", "desc B"]))

    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions/image",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": CAT},
        files={"file": ("a.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 2
    got = await client.get(f"{BASE}/{sid}")
    assert {a["description"] for a in got.json()["assumptions"]} == {"desc A", "desc B"}


async def test_image_upload_rejects_non_image(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/assumptions/image",
        data={"project_id": "P1", "updated_by": "u", "category": CAT},
        files={"file": ("a.txt", b"nope", "text/plain")},
    )
    assert resp.status_code == 400


# =============================================================================
# invalidate_verification seam
# =============================================================================

async def test_add_does_not_flag_never_verified(client, db):
    sid = await _seed_study(db, verified=False)
    await _add(client, sid, "a")
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc.get("needs_reverification") in (None, False)


async def test_add_flags_verified_study(client, db):
    sid = await _seed_study(db, verified=True)
    await _add(client, sid, "a")
    doc = await db.hara_studies.find_one({"_id": ObjectId(sid)})
    assert doc["needs_reverification"] is True
    
# =============================================================================
# COVERAGE-LIFT — MachineInfoService direct arms (update guards, bulk empty, parse)
# =============================================================================

import pytest as _pytest
from fastapi import HTTPException as _HTTPExc

from app.services.machine_info_service import MachineInfoService
from app.models.machine_info import (
    MachineAssumptionCreate as _MACreate,
    MachineAssumptionUpdate as _MAUpdate,
)


async def _svc_seed(db, svc, sid):
    """Seed one assumption via the service so update/parse have a target."""
    await svc.add_assumption(sid, _MACreate(description="orig", category=CAT))
    doc = await svc.get(sid)
    return doc["assumptions"][0]["assumptionId"]


async def test_update_assumption_description_only(client, db):
    """Only description provided → the category guard's False arm is taken."""
    sid = await _seed_study(db)
    svc = MachineInfoService(db)
    aid = await _svc_seed(db, svc, sid)
    out = await svc.update_assumption(sid, aid, _MAUpdate(description="edited"))
    a = out["assumptions"][0]
    assert a["description"] == "edited"
    assert a["category"] == CAT     # unchanged (category was None → skipped)


async def test_update_assumption_category_only(client, db):
    """Only category provided → the description guard's False arm is taken."""
    sid = await _seed_study(db)
    svc = MachineInfoService(db)
    aid = await _svc_seed(db, svc, sid)
    out = await svc.update_assumption(sid, aid, _MAUpdate(category="experience_of_use"))
    a = out["assumptions"][0]
    assert a["description"] == "orig"                 # unchanged
    assert a["category"] == "experience_of_use"


async def test_bulk_add_empty_returns_zero(db):
    """All-blank descriptions → cleaned empty → early return 0, no write."""
    sid = await _seed_study(db)
    svc = MachineInfoService(db)
    n = await svc.bulk_add_assumptions(sid, ["", "   ", None], CAT)
    assert n == 0
    assert await svc.get(sid) is None      # nothing written


async def test_parse_excel_unreadable_raises_400(db):
    svc = MachineInfoService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_descriptions_excel(b"not a real xlsx")
    assert exc.value.status_code == 400


async def test_parse_excel_empty_sheet_returns_empty(db):
    svc = MachineInfoService(db)
    # header-only sheet → after dropna(how="all") the frame is empty → []
    xlsx = _xlsx(["description"], [])
    assert await svc.parse_descriptions_excel(xlsx) == []


async def test_parse_excel_skips_blank_and_nan_cells(db):
    svc = MachineInfoService(db)
    # A real row, a blank string row, and an all-empty (→ NaN) row.
    xlsx = _xlsx(["description"], [["real one"], [""], [None], ["real two"]])
    out = await svc.parse_descriptions_excel(xlsx)
    assert out == ["real one", "real two"]