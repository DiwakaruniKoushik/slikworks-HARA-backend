# tests/integration/test_architecture.py
"""
Tests for ArchitectureService (app/services/architecture_service.py) exercised
DIRECTLY against the testcontainer db — the architecture router is NOT mounted
in main.py, so there is no HTTP surface to hit. The route tier is intentionally
left uncovered and documented; the service + repo carry all the logic worth
testing.

All operations are pure CRUD over the hara_architectures collection — no LLM.

Pinned against source:
  * upload_architecture rejects file_size > 10MB with HTTP 400; otherwise creates
    and returns the response WITH file_data included.
  * file_data is stripped from list/get responses unless include_file_data=True.
  * get_architecture / delete raise 404 when missing; get_by_id returns None for
    a non-ObjectId string (→ 404 at the service).
  * Single-visible invariant: toggling one architecture visible=True unsets
    is_visible on every OTHER architecture in the same study.
  * get_visible_architecture returns the one visible arch (with file_data), or
    None when none is visible.

The service returns pydantic ArchitectureResponse objects, so assertions use the
Python field names (is_visible, file_data, …), not the camelCase serialization
aliases.
"""

from fastapi import HTTPException
import pytest

from app.services.architecture_service import ArchitectureService
from app.models.architecture import ArchitectureCreate

pytestmark = pytest.mark.asyncio


# =============================================================================
# Helpers
# =============================================================================

def _create(**overrides) -> ArchitectureCreate:
    data = {
        "project_id": "P1", "hara_study_id": "HARA-1",
        "filename": "arch.png", "file_type": "image/png",
        "file_size": 1024, "uploaded_by": "u@x.com",
        "is_visible": False, "file_data": "base64blob",
    }
    data.update(overrides)
    return ArchitectureCreate(**data)


# =============================================================================
# UPLOAD
# =============================================================================

async def test_upload_returns_response_with_file_data(db):
    svc = ArchitectureService(db)
    resp = await svc.upload_architecture(_create(filename="diagram.svg"))
    assert resp.filename == "diagram.svg"
    assert resp.file_data == "base64blob"     # included on upload
    assert resp.is_visible is False
    assert resp.id                              # populated ObjectId string
    # persisted
    doc = await db.hara_architectures.find_one({"_id__str": None}) or \
        await db.hara_architectures.find_one({"filename": "diagram.svg"})
    assert doc is not None


async def test_upload_rejects_oversize_file(db):
    svc = ArchitectureService(db)
    too_big = 10 * 1024 * 1024 + 1
    with pytest.raises(HTTPException) as exc:
        await svc.upload_architecture(_create(file_size=too_big))
    assert exc.value.status_code == 400
    # nothing persisted
    assert await db.hara_architectures.count_documents({}) == 0


async def test_upload_at_size_limit_is_allowed(db):
    svc = ArchitectureService(db)
    at_limit = 10 * 1024 * 1024   # exactly 10MB — not over
    resp = await svc.upload_architecture(_create(file_size=at_limit))
    assert resp.file_size == at_limit


# =============================================================================
# READ
# =============================================================================

async def test_get_by_study_strips_file_data_by_default(db):
    svc = ArchitectureService(db)
    await svc.upload_architecture(_create(hara_study_id="HARA-1", filename="a.png"))
    await svc.upload_architecture(_create(hara_study_id="HARA-1", filename="b.png"))

    default = await svc.get_architectures_by_study("HARA-1")
    assert len(default) == 2
    assert all(a.file_data is None for a in default)   # stripped

    with_data = await svc.get_architectures_by_study("HARA-1", include_file_data=True)
    assert all(a.file_data == "base64blob" for a in with_data)


async def test_get_by_study_scoped(db):
    svc = ArchitectureService(db)
    await svc.upload_architecture(_create(hara_study_id="HARA-1"))
    await svc.upload_architecture(_create(hara_study_id="HARA-2"))
    only_1 = await svc.get_architectures_by_study("HARA-1")
    assert len(only_1) == 1
    assert only_1[0].hara_study_id == "HARA-1"


async def test_get_architecture_by_id(db):
    svc = ArchitectureService(db)
    created = await svc.upload_architecture(_create(filename="x.png"))
    got = await svc.get_architecture(created.id)
    assert got.id == created.id
    assert got.filename == "x.png"
    assert got.file_data is None      # stripped unless include_file_data


async def test_get_architecture_404_missing(db):
    from bson import ObjectId
    svc = ArchitectureService(db)
    with pytest.raises(HTTPException) as exc:
        await svc.get_architecture(str(ObjectId()))
    assert exc.value.status_code == 404


async def test_get_architecture_404_invalid_objectid(db):
    """A non-ObjectId string → repo.get_by_id returns None → 404 (not a crash)."""
    svc = ArchitectureService(db)
    with pytest.raises(HTTPException) as exc:
        await svc.get_architecture("not-an-objectid")
    assert exc.value.status_code == 404


# =============================================================================
# VISIBILITY — single-visible invariant
# =============================================================================

async def test_toggle_visibility_true(db):
    svc = ArchitectureService(db)
    created = await svc.upload_architecture(_create())
    updated = await svc.toggle_architecture_visibility(created.id, True)
    assert updated.is_visible is True


async def test_toggle_visibility_enforces_single_visible(db):
    """Making a second architecture visible unsets the first (one visible per study)."""
    svc = ArchitectureService(db)
    a = await svc.upload_architecture(_create(hara_study_id="HARA-1", filename="a.png"))
    b = await svc.upload_architecture(_create(hara_study_id="HARA-1", filename="b.png"))

    await svc.toggle_architecture_visibility(a.id, True)
    await svc.toggle_architecture_visibility(b.id, True)

    a_after = await svc.get_architecture(a.id)
    b_after = await svc.get_architecture(b.id)
    assert a_after.is_visible is False    # unset when b became visible
    assert b_after.is_visible is True


async def test_toggle_visibility_off(db):
    svc = ArchitectureService(db)
    created = await svc.upload_architecture(_create())
    await svc.toggle_architecture_visibility(created.id, True)
    updated = await svc.toggle_architecture_visibility(created.id, False)
    assert updated.is_visible is False


async def test_toggle_visibility_404_missing(db):
    from bson import ObjectId
    svc = ArchitectureService(db)
    with pytest.raises(HTTPException) as exc:
        await svc.toggle_architecture_visibility(str(ObjectId()), True)
    assert exc.value.status_code == 404


async def test_get_visible_architecture(db):
    svc = ArchitectureService(db)
    a = await svc.upload_architecture(_create(hara_study_id="HARA-1", filename="a.png"))
    b = await svc.upload_architecture(_create(hara_study_id="HARA-1", filename="b.png"))
    await svc.toggle_architecture_visibility(b.id, True)

    visible = await svc.get_visible_architecture("HARA-1")
    assert visible is not None
    assert visible.id == b.id
    assert visible.file_data == "base64blob"   # included


async def test_get_visible_architecture_none_when_all_hidden(db):
    svc = ArchitectureService(db)
    await svc.upload_architecture(_create(hara_study_id="HARA-1"))
    visible = await svc.get_visible_architecture("HARA-1")
    assert visible is None


# =============================================================================
# DELETE
# =============================================================================

async def test_delete_architecture(db):
    svc = ArchitectureService(db)
    created = await svc.upload_architecture(_create())
    result = await svc.delete_architecture(created.id)
    assert result["message"] == "Architecture deleted successfully"
    assert await db.hara_architectures.count_documents({}) == 0


async def test_delete_architecture_404_missing(db):
    from bson import ObjectId
    svc = ArchitectureService(db)
    with pytest.raises(HTTPException) as exc:
        await svc.delete_architecture(str(ObjectId()))
    assert exc.value.status_code == 404


async def test_delete_architecture_404_invalid_objectid(db):
    svc = ArchitectureService(db)
    with pytest.raises(HTTPException) as exc:
        await svc.delete_architecture("not-valid")
    assert exc.value.status_code == 404