from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional

from app.deps import get_db, get_mongo_user_id
from app.models.vehicle_info import VehicleInfoUpdate, VehicleInfoResponse
from app.services.vehicle_info_service import VehicleInfoService
from app.utils.webhook_helper import trigger_hara_update_webhook

router = APIRouter()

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