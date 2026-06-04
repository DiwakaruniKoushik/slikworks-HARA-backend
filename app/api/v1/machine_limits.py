# app/api/v1/machine_limits.py

"""
ISO 12100 "Machine Limits" API — four categorized limit tables (use / space /
time / other).

Mount prefix (in main.py):
    app.include_router(machine_limits.router, prefix="/api/v1/machine-limits", tags=["machine-limits"])

One document per HARA study in `hara_machine_limits`. Mirrors the machine-info
router: every mutation triggers the collaboration webhook and invalidates
verification.
"""

import base64
from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel

from app.deps import get_db
from app.models.machine_limits import (
    MachineLimitCreate,
    MachineLimitUpdate,
    MachineLimitCategory,
)
from app.models.hara_data import BulkUploadResponse
from app.services.machine_limits_service import MachineLimitsService
from app.services.hara_image_processor import HaraImageProcessor
from app.utils.webhook_helper import trigger_hara_update_webhook
from app.utils.hara_invalidate import invalidate_verification

router = APIRouter()


# =============================================================================
# READ
# =============================================================================

@router.get(
    "/{hara_study_id}",
    status_code=status.HTTP_200_OK,
    summary="Get machine limits for a HARA study",
)
async def get_machine_limits(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    return await MachineLimitsService(db).get(hara_study_id)


# =============================================================================
# LIMITS — CRUD
# =============================================================================

@router.post(
    "/{hara_study_id}/limits",
    status_code=status.HTTP_201_CREATED,
    summary="Add a machine limit",
)
async def add_limit(
    hara_study_id: str,
    data:          MachineLimitCreate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await MachineLimitsService(db).add_limit(hara_study_id, data, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_limits",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.patch(
    "/{hara_study_id}/limits/{limit_id}",
    status_code=status.HTTP_200_OK,
    summary="Update a machine limit",
)
async def update_limit(
    hara_study_id: str,
    limit_id:      str,
    data:          MachineLimitUpdate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await MachineLimitsService(db).update_limit(
        hara_study_id, limit_id, data, updated_by,
    )

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_limits",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.delete(
    "/{hara_study_id}/limits/{limit_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a machine limit",
)
async def delete_limit(
    hara_study_id: str,
    limit_id:      str,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await MachineLimitsService(db).delete_limit(
        hara_study_id, limit_id, updated_by,
    )

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_limits",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


# =============================================================================
# LIMITS — EXCEL UPLOAD
# =============================================================================

@router.post(
    "/{hara_study_id}/limits/excel",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload machine limits from Excel",
)
async def upload_limits_excel(
    hara_study_id: str,
    project_id:    str                   = Form(...),
    updated_by:    str                   = Form(...),
    category:      MachineLimitCategory  = Form(...),
    file:          UploadFile            = File(...),
    db:            AsyncIOMotorDatabase  = Depends(get_db),
):
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be an Excel file (.xlsx or .xls)",
        )

    svc          = MachineLimitsService(db)
    raw_bytes    = await file.read()
    descriptions = await svc.parse_descriptions_excel(raw_bytes)
    count        = await svc.bulk_add_limits(hara_study_id, descriptions, category, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_limits",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return BulkUploadResponse(
        data_type="machine_limits",
        count=count,
        items=[{"description": d, "category": category} for d in descriptions],
    )


# =============================================================================
# LIMITS — IMAGE / PDF UPLOAD
# =============================================================================

@router.post(
    "/{hara_study_id}/limits/image",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload machine limits from an image or PDF",
)
async def upload_limits_image(
    hara_study_id: str,
    project_id:    str                   = Form(...),
    updated_by:    str                   = Form(...),
    category:      MachineLimitCategory  = Form(...),
    file:          UploadFile            = File(...),
    db:            AsyncIOMotorDatabase  = Depends(get_db),
):
    if not file.content_type or not (
        file.content_type.startswith("image/") or file.content_type == "application/pdf"
    ):
        raise HTTPException(status_code=400, detail="File must be an image or PDF")

    file_b64     = base64.b64encode(await file.read()).decode("utf-8")
    descriptions = await HaraImageProcessor().extract_descriptions(
        file_b64, file.content_type, "machine limits",
    )

    svc   = MachineLimitsService(db)
    count = await svc.bulk_add_limits(hara_study_id, descriptions, category, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_limits",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return BulkUploadResponse(
        data_type="machine_limits",
        count=count,
        items=[{"description": d, "category": category} for d in descriptions],
    )


# =============================================================================
# LIMITS — JSON UPLOAD
# =============================================================================

class MachineLimitsJsonRequest(BaseModel):
    project_id:   str
    updated_by:   str
    category:     MachineLimitCategory
    descriptions: List[str]


@router.post(
    "/{hara_study_id}/limits/json",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Bulk add machine limits from JSON",
)
async def upload_limits_json(
    hara_study_id: str,
    data:          MachineLimitsJsonRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc   = MachineLimitsService(db)
    count = await svc.bulk_add_limits(
        hara_study_id, data.descriptions, data.category, data.updated_by,
    )

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.updated_by,
        update_type = "machine_limits",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return BulkUploadResponse(
        data_type="machine_limits",
        count=count,
        items=[{"description": d, "category": data.category} for d in data.descriptions],
    )
