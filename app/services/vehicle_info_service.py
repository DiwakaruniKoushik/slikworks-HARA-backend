from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional
from fastapi import HTTPException, status

from app.models.vehicle_info import (
    VehicleInfoInDB,
    VehicleInfoUpdate,
    VehicleInfoResponse,
)
from app.repos.vehicle_info_repo import VehicleInfoRepository


class VehicleInfoService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.repo = VehicleInfoRepository(db)

    def _to_response(self, vehicle_info: VehicleInfoInDB) -> VehicleInfoResponse:
        data = vehicle_info.model_dump(by_alias=False)
        if "_id" in data:
            data["id"] = str(data.pop("_id"))
        elif "id" in data and not isinstance(data["id"], str):
            data["id"] = str(data["id"])
        return VehicleInfoResponse.model_validate(data)

    async def upsert(
        self,
        hara_study_id: str,
        update_data:   VehicleInfoUpdate,
        updated_by:    Optional[str] = None,
    ) -> VehicleInfoResponse:
        result = await self.repo.upsert(hara_study_id, update_data, updated_by)
        if not result:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save vehicle information",
            )
        return self._to_response(result)

    async def get_by_study_id(self, hara_study_id: str) -> Optional[VehicleInfoResponse]:
        result = await self.repo.get_by_study_id(hara_study_id)
        if not result:
            return None
        return self._to_response(result)

    async def delete_by_study_id(self, hara_study_id: str) -> bool:
        return await self.repo.delete_by_study_id(hara_study_id)