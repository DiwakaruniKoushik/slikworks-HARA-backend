from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional
from bson import ObjectId
from datetime import datetime

from app.deps import get_db, get_mongo_user_id
from app.models.vehicle_info import (
    VehicleInfoUpdate, VehicleInfoResponse,
    AssumptionCreate, AssumptionUpdate,
)
from app.services.vehicle_info_service import VehicleInfoService
from app.utils.webhook_helper import trigger_hara_update_webhook
from app.utils.hara_invalidate import invalidate_verification

router = APIRouter()
# =============================================================================
# VEHICLE INFO
# =============================================================================

@router.patch(
    "/{hara_study_id}",
    response_model=VehicleInfoResponse,
    status_code=status.HTTP_200_OK,
)
async def upsert_vehicle_info(
    hara_study_id: str,
    data:          VehicleInfoUpdate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = VehicleInfoService(db)
    result  = await service.upsert(hara_study_id, data, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "vehicle_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.get(
    "/{hara_study_id}",
    response_model=Optional[VehicleInfoResponse],
    status_code=status.HTTP_200_OK,
)
async def get_vehicle_info(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = VehicleInfoService(db)
    return await service.get_by_study_id(hara_study_id)


# =============================================================================
# ASSUMPTIONS
# =============================================================================

@router.post(
    "/{hara_study_id}/assumptions",
    response_model=VehicleInfoResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_assumption(
    hara_study_id: str,
    data:          AssumptionCreate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = VehicleInfoService(db)
    result  = await service.add_assumption(hara_study_id, data, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "vehicle_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.patch(
    "/{hara_study_id}/assumptions/{assumption_id}",
    response_model=VehicleInfoResponse,
    status_code=status.HTTP_200_OK,
)
async def update_assumption(
    hara_study_id: str,
    assumption_id: str,
    data:          AssumptionUpdate,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = VehicleInfoService(db)
    result  = await service.update_assumption(hara_study_id, assumption_id, data, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "vehicle_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result


@router.delete(
    "/{hara_study_id}/assumptions/{assumption_id}",
    response_model=VehicleInfoResponse,
    status_code=status.HTTP_200_OK,
)
async def delete_assumption(
    hara_study_id: str,
    assumption_id: str,
    project_id:    str,
    updated_by:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = VehicleInfoService(db)
    result  = await service.delete_assumption(hara_study_id, assumption_id, updated_by)

    await trigger_hara_update_webhook(
        project_id  = project_id,
        user_email  = updated_by,
        update_type = "vehicle_information",
        hara_id     = hara_study_id,
    )
    await invalidate_verification(db, hara_study_id)
    return result

from pydantic import BaseModel as _BaseModel

class BannerDismissRequest(_BaseModel):
    project_id:   str
    dismissed_by: str
    banner_type:  str   # "mapping" | "assessment"

@router.post(
    "/{hara_study_id}/banner-dismiss",
    status_code=status.HTTP_200_OK,
)
async def dismiss_stale_banner(
    hara_study_id: str,
    data:          BannerDismissRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.dismissed_by,
        update_type = "banner_dismissed",
        hara_id     = hara_study_id,
        metadata    = {"bannerType": data.banner_type},
    )
    return {"success": True}