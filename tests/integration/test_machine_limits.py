# tests/integration/test_machine_limits.py
"""
Integration tests for app/api/v1/machine_limits.py (prefix /api/v1/machine-limits)
— ISO 12100 machine "limits" (use / space / time / other).

Structural mirror of machine_info: same CRUD + json/excel/image bulk-upload
shape, same invalidate seam. Deltas: sub-array is `limits` (limitId), category is
MachineLimitCategory = {use, space, time, other}, bulk dataType is
'machine_limits'. Like machine_info (and unlike vehicle_info) it seeds created_at
on insert and returns a plain dict with no response_model — so no
BUG-vehicle-info-1 — and it 404s on update/delete of a missing id.
"""

import io
import json

from bson import ObjectId
import openpyxl
import pytest

pytestmark = pytest.mark.asyncio

BASE = "/api/v1/machine-limits"
Q = "project_id=P1&updated_by=u@x.com"
CAT = "use"   # a valid MachineLimitCategory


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
        f"{BASE}/{sid}/limits?{Q}",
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
# ADD (first write safe)
# =============================================================================

async def test_add_limit_first_write_succeeds(client, db):
    sid = await _seed_study(db)
    body = await _add(client, sid, "max operating speed 5 m/s")
    assert body["haraStudyId"] == sid
    assert len(body["limits"]) == 1
    lim = body["limits"][0]
    assert lim["description"] == "max operating speed 5 m/s"
    assert lim["category"] == "use"
    assert lim["limitId"]


async def test_add_multiple_limits_accumulate(client, db):
    sid = await _seed_study(db)
    await _add(client, sid, "first", category="use")
    body = await _add(client, sid, "second", category="space")
    descs = [l["description"] for l in body["limits"]]
    assert descs == ["first", "second"]
    assert {l["category"] for l in body["limits"]} == {"use", "space"}


@pytest.mark.parametrize("category", ["use", "space", "time", "other"])
async def test_add_accepts_all_valid_categories(client, db, category):
    sid = await _seed_study(db)
    body = await _add(client, sid, "x", category=category)
    assert body["limits"][0]["category"] == category


async def test_add_rejects_invalid_category(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits?{Q}", json={"description": "x", "category": "temperature"}
    )
    assert resp.status_code == 422


async def test_add_rejects_empty_description(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits?{Q}", json={"description": "", "category": CAT}
    )
    assert resp.status_code == 422


# =============================================================================
# UPDATE
# =============================================================================

async def test_update_limit(client, db):
    sid = await _seed_study(db)
    body = await _add(client, sid, "orig")
    lid = body["limits"][0]["limitId"]
    resp = await client.patch(
        f"{BASE}/{sid}/limits/{lid}?{Q}",
        json={"description": "edited", "category": "time"},
    )
    assert resp.status_code == 200
    lim = resp.json()["limits"][0]
    assert lim["description"] == "edited"
    assert lim["category"] == "time"


async def test_update_limit_404_when_missing(client, db):
    sid = await _seed_study(db)
    await _add(client, sid, "orig")
    resp = await client.patch(
        f"{BASE}/{sid}/limits/{ObjectId()}?{Q}", json={"description": "x"}
    )
    assert resp.status_code == 404


# =============================================================================
# DELETE (404 on missing)
# =============================================================================

async def test_delete_limit(client, db):
    sid = await _seed_study(db)
    await _add(client, sid, "a")
    b2 = await _add(client, sid, "b")
    lid_a = b2["limits"][0]["limitId"]
    resp = await client.delete(f"{BASE}/{sid}/limits/{lid_a}?{Q}")
    assert resp.status_code == 200
    assert [l["description"] for l in resp.json()["limits"]] == ["b"]


async def test_delete_limit_404_when_missing(client, db):
    sid = await _seed_study(db)
    await _add(client, sid, "a")
    resp = await client.delete(f"{BASE}/{sid}/limits/{ObjectId()}?{Q}")
    assert resp.status_code == 404


# =============================================================================
# JSON BULK UPLOAD
# =============================================================================

async def test_json_upload(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits/json",
        json={
            "project_id": "P1", "updated_by": "u@x.com", "category": CAT,
            "descriptions": ["one", "two", "three"],
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["count"] == 3
    assert data["dataType"] == "machine_limits"

    got = await client.get(f"{BASE}/{sid}")
    assert len(got.json()["limits"]) == 3


async def test_json_upload_rejects_bad_category(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits/json",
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
        f"{BASE}/{sid}/limits/excel",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": CAT},
        files={"file": ("a.xlsx", xlsx,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 3   # empty row dropped
    got = await client.get(f"{BASE}/{sid}")
    assert {l["description"] for l in got.json()["limits"]} == {
        "limit one", "limit two", "limit three"
    }


async def test_excel_upload_rejects_non_xlsx(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits/excel",
        data={"project_id": "P1", "updated_by": "u", "category": CAT},
        files={"file": ("a.txt", b"not excel", "text/plain")},
    )
    assert resp.status_code == 400


# =============================================================================
# IMAGE BULK UPLOAD (sync LLM fake)
# =============================================================================

async def test_image_upload(client, db, anthropic):
    anthropic.add(lambda kw: True, text=json.dumps(["lim A", "lim B"]))
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits/image",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": CAT},
        files={"file": ("a.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 201
    assert resp.json()["count"] == 2
    got = await client.get(f"{BASE}/{sid}")
    assert {l["description"] for l in got.json()["limits"]} == {"lim A", "lim B"}


async def test_image_upload_rejects_non_image(client, db):
    sid = await _seed_study(db)
    resp = await client.post(
        f"{BASE}/{sid}/limits/image",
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
# COVERAGE-LIFT — MachineLimitsService direct arms (update guards, bulk empty, parse)
# =============================================================================

import pytest as _pytest
from fastapi import HTTPException as _HTTPExc

from app.services.machine_limits_service import MachineLimitsService
from app.models.machine_limits import (
    MachineLimitCreate as _MLCreate,
    MachineLimitUpdate as _MLUpdate,
)


async def _svc_seed_l(db, svc, sid):
    await svc.add_limit(sid, _MLCreate(description="orig", category=CAT))
    doc = await svc.get(sid)
    return doc["limits"][0]["limitId"]


async def test_update_limit_description_only(client, db):
    """Only description provided → the category guard's False arm is taken."""
    sid = await _seed_study(db)
    svc = MachineLimitsService(db)
    lid = await _svc_seed_l(db, svc, sid)
    out = await svc.update_limit(sid, lid, _MLUpdate(description="edited"))
    lim = out["limits"][0]
    assert lim["description"] == "edited"
    assert lim["category"] == CAT     # unchanged


async def test_update_limit_category_only(client, db):
    """Only category provided → the description guard's False arm is taken."""
    sid = await _seed_study(db)
    svc = MachineLimitsService(db)
    lid = await _svc_seed_l(db, svc, sid)
    out = await svc.update_limit(sid, lid, _MLUpdate(category="time"))
    lim = out["limits"][0]
    assert lim["description"] == "orig"     # unchanged
    assert lim["category"] == "time"


async def test_bulk_add_limits_empty_returns_zero(db):
    sid = await _seed_study(db)
    svc = MachineLimitsService(db)
    n = await svc.bulk_add_limits(sid, ["", "   ", None], CAT)
    assert n == 0
    assert await svc.get(sid) is None


async def test_parse_excel_unreadable_raises_400(db):
    svc = MachineLimitsService(db)
    with _pytest.raises(_HTTPExc) as exc:
        await svc.parse_descriptions_excel(b"not a real xlsx")
    assert exc.value.status_code == 400


async def test_parse_excel_empty_sheet_returns_empty(db):
    svc = MachineLimitsService(db)
    xlsx = _xlsx(["description"], [])
    assert await svc.parse_descriptions_excel(xlsx) == []


async def test_parse_excel_skips_blank_and_nan_cells(db):
    svc = MachineLimitsService(db)
    xlsx = _xlsx(["description"], [["real one"], [""], [None], ["real two"]])
    out = await svc.parse_descriptions_excel(xlsx)
    assert out == ["real one", "real two"]
    
# =============================================================================
# COVERAGE-LIFT — extract_descriptions arms via limits/image route
# (422 not-a-list, 400 no-items, happy path incl. _media_block PDF)
# =============================================================================

import json as _json_ml
from bson import ObjectId as _OID_ml

_ML_BASE = "/api/v1/machine-limits"


async def _mk_ml_study(db) -> str:
    sid = _OID_ml()
    await db.hara_studies.insert_one({
        "_id": sid, "project_id": "P1", "name": "S", "status": "draft",
        "version": 1, "study_type": "iso12100",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
    })
    return str(sid)


async def test_limits_image_happy_extracts_descriptions(client, db, anthropic):
    """Happy path: vision returns a JSON array of strings → bulk_add_limits → 201.
    Exercises extract_descriptions' success path end-to-end."""
    sid = await _mk_ml_study(db)
    anthropic.add(anthropic.user_contains("machine limits"),
                  text=_json_ml.dumps(["Max reach 2m", "Operating temp 0-40C"]))
    resp = await client.post(
        f"{_ML_BASE}/{sid}/limits/image",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": "space"},
        files={"file": ("limits.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["count"] == 2


async def test_limits_image_pdf_accepted(client, db, anthropic):
    """A PDF upload routes through _media_block's document branch → 201."""
    sid = await _mk_ml_study(db)
    anthropic.add(anthropic.user_contains("machine limits"),
                  text=_json_ml.dumps(["Max payload 50kg"]))
    resp = await client.post(
        f"{_ML_BASE}/{sid}/limits/image",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": "use"},
        files={"file": ("limits.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["count"] == 1


async def test_limits_image_422_not_a_json_array(client, db, anthropic):
    """Vision returns a JSON object (not a list) → 422 'not a JSON array' (222)."""
    sid = await _mk_ml_study(db)
    anthropic.add(anthropic.user_contains("machine limits"),
                  text=_json_ml.dumps({"oops": "object"}))
    resp = await client.post(
        f"{_ML_BASE}/{sid}/limits/image",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": "space"},
        files={"file": ("limits.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 422


async def test_limits_image_400_no_items(client, db, anthropic):
    """Vision returns an array of only blank strings → items empty → 400 (228)."""
    sid = await _mk_ml_study(db)
    anthropic.add(anthropic.user_contains("machine limits"),
                  text=_json_ml.dumps(["", "   ", ""]))   # all blank → stripped out
    resp = await client.post(
        f"{_ML_BASE}/{sid}/limits/image",
        data={"project_id": "P1", "updated_by": "u@x.com", "category": "space"},
        files={"file": ("limits.png", b"\x89PNG\r\n\x1a\n fake", "image/png")},
    )
    assert resp.status_code == 400


async def test_limits_image_400_non_image(client, db):
    """Route guard: non-image/non-pdf content_type → 400 (before processor)."""
    sid = await _mk_ml_study(db)
    resp = await client.post(
        f"{_ML_BASE}/{sid}/limits/image",
        data={"project_id": "P1", "updated_by": "u", "category": "space"},
        files={"file": ("limits.txt", b"nope", "text/plain")},
    )
    assert resp.status_code == 400