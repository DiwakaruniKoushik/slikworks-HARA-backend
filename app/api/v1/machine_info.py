# app/api/v1/machine_info.py

"""
ISO 12100 "Machine Information" API — four categorized assumption tables.

Mount prefix (in main.py):
    app.include_router(machine_info.router, prefix="/api/v1/machine-info", tags=["machine-info"])

One document per HARA study in `hara_machine_info`. Mirrors the vehicle-info
assumptions router: every mutation triggers the collaboration webhook and
invalidates verification.
"""

import base64
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel

from app.deps import get_db
from app.models.machine_info import (
    MachineAssumptionCreate,
    MachineAssumptionUpdate,
    MachineInfoCategory,
)
from app.models.hara_data import BulkUploadResponse
from app.services.machine_info_service import MachineInfoService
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
    summary="Get machine information for a HARA study",
)
async def get_machine_info(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    return await MachineInfoService(db).get(hara_study_id)


# =============================================================================
# ASSUMPTIONS — CRUD
# =============================================================================

@router.post(
    "/{hara_study_id}/assumptions",
    status_code=status.HTTP_201_CREATED,
    summary="Add a machine information assumption",
)
async def add_assumption(
    hara_study_id: str,
    data:          MachineAssumptionCreate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await MachineInfoService(db).add_assumption(hara_study_id, data, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.patch(
    "/{hara_study_id}/assumptions/{assumption_id}",
    status_code=status.HTTP_200_OK,
    summary="Update a machine information assumption",
)
async def update_assumption(
    hara_study_id: str,
    assumption_id: str,
    data:          MachineAssumptionUpdate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await MachineInfoService(db).update_assumption(
        hara_study_id, assumption_id, data, updated_by,
    )

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.delete(
    "/{hara_study_id}/assumptions/{assumption_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a machine information assumption",
)
async def delete_assumption(
    hara_study_id: str,
    assumption_id: str,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await MachineInfoService(db).delete_assumption(
        hara_study_id, assumption_id, updated_by,
    )

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


# =============================================================================
# ASSUMPTIONS — EXCEL UPLOAD
# =============================================================================

@router.post(
    "/{hara_study_id}/assumptions/excel",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload machine information assumptions from Excel",
)
async def upload_assumptions_excel(
    hara_study_id: str,
    project_id:    str                  = Form(...),
    updated_by:    str                  = Form(...),
    category:      MachineInfoCategory  = Form(...),
    file:          UploadFile           = File(...),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be an Excel file (.xlsx or .xls)",
        )

    svc          = MachineInfoService(db)
    raw_bytes    = await file.read()
    descriptions = await svc.parse_descriptions_excel(raw_bytes)
    count        = await svc.bulk_add_assumptions(hara_study_id, descriptions, category, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return BulkUploadResponse(
        data_type="machine_assumptions",
        count=count,
        items=[{"description": d, "category": category} for d in descriptions],
    )


# =============================================================================
# ASSUMPTIONS — IMAGE / PDF UPLOAD
# =============================================================================

@router.post(
    "/{hara_study_id}/assumptions/image",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload machine information assumptions from an image or PDF",
)
async def upload_assumptions_image(
    hara_study_id: str,
    project_id:    str                  = Form(...),
    updated_by:    str                  = Form(...),
    category:      MachineInfoCategory  = Form(...),
    file:          UploadFile           = File(...),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not file.content_type or not (
        file.content_type.startswith("image/") or file.content_type == "application/pdf"
    ):
        raise HTTPException(status_code=400, detail="File must be an image or PDF")

    file_b64     = base64.b64encode(await file.read()).decode("utf-8")
    descriptions = await HaraImageProcessor().extract_descriptions(
        file_b64, file.content_type, "machine information assumptions",
    )

    svc   = MachineInfoService(db)
    count = await svc.bulk_add_assumptions(hara_study_id, descriptions, category, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "machine_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return BulkUploadResponse(
        data_type="machine_assumptions",
        count=count,
        items=[{"description": d, "category": category} for d in descriptions],
    )


# =============================================================================
# ASSUMPTIONS — JSON UPLOAD
# =============================================================================

class MachineAssumptionsJsonRequest(BaseModel):
    project_id:   str
    updated_by:   str
    category:     MachineInfoCategory
    descriptions: List[str]


@router.post(
    "/{hara_study_id}/assumptions/json",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Bulk add machine information assumptions from JSON",
)
async def upload_assumptions_json(
    hara_study_id: str,
    data:          MachineAssumptionsJsonRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc   = MachineInfoService(db)
    count = await svc.bulk_add_assumptions(
        hara_study_id, data.descriptions, data.category, data.updated_by,
    )

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.updated_by,
        update_type = "machine_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return BulkUploadResponse(
        data_type="machine_assumptions",
        count=count,
        items=[{"description": d, "category": data.category} for d in data.descriptions],
    )
