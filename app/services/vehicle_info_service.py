from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional
from fastapi import HTTPException, status

from app.models.vehicle_info import (
    VehicleInfoInDB,
    VehicleInfoUpdate,
    VehicleInfoResponse,
    AssumptionCreate,
    AssumptionUpdate,
)
from app.repos.vehicle_info_repo import VehicleInfoRepository


class VehicleInfoService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.repo = VehicleInfoRepository(db)

    # ── Serialisation ─────────────────────────────────────────────────────────

    def _doc_to_response(self, doc: dict) -> VehicleInfoResponse:
        assumptions = doc.get("assumptions") or []
        steering    = doc.get("steering_capability") or {}
        return VehicleInfoResponse.model_validate({
            "id":                str(doc.get("_id", doc.get("id", ""))),
            "hara_study_id":     doc.get("hara_study_id"),
            "vehicle_type":      doc.get("vehicle_type"),
            "automation_type":   doc.get("automation_type"),
            "max_acceleration":  doc.get("max_acceleration"),
            "max_deceleration":  doc.get("max_deceleration"),
            "max_speed":         doc.get("max_speed"),
            "steering_capability": {
                "velocity_ms":        steering.get("velocity_ms"),
                "steering_angle_deg": steering.get("steering_angle_deg"),
            } if steering else None,
            "assumptions": [
                {
                    "assumption_id": a.get("assumption_id", ""),
                    "description":   a.get("description", ""),
                    "created_at":    a.get("created_at"),
                }
                for a in assumptions
            ],
            "updated_by": doc.get("updated_by"),
            "created_at": doc.get("created_at"),
            "updated_at": doc.get("updated_at"),
        })

    def _to_response(self, vehicle_info: VehicleInfoInDB) -> VehicleInfoResponse:
        data = vehicle_info.model_dump(by_alias=False)
        if "_id" in data:
            data["id"] = str(data.pop("_id"))
        return self._doc_to_response(data)

    # ── Vehicle info ──────────────────────────────────────────────────────────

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
        doc = await self.repo.get_raw(hara_study_id)
        return self._doc_to_response(doc)

    async def get_by_study_id(self, hara_study_id: str) -> Optional[VehicleInfoResponse]:
        doc = await self.repo.get_raw(hara_study_id)
        if not doc:
            return None
        return self._doc_to_response(doc)

    async def delete_by_study_id(self, hara_study_id: str) -> bool:
        return await self.repo.delete_by_study_id(hara_study_id)

    # ── Assumptions ───────────────────────────────────────────────────────────

    async def add_assumption(
        self,
        hara_study_id: str,
        data:          AssumptionCreate,
        updated_by:    Optional[str] = None,
    ) -> VehicleInfoResponse:
        result = await self.repo.add_assumption(hara_study_id, data, updated_by)
        if not result:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to add assumption",
            )
        doc = await self.repo.get_raw(hara_study_id)
        return self._doc_to_response(doc)

    async def update_assumption(
        self,
        hara_study_id: str,
        assumption_id: str,
        data:          AssumptionUpdate,
        updated_by:    Optional[str] = None,
    ) -> VehicleInfoResponse:
        result = await self.repo.update_assumption(hara_study_id, assumption_id, data, updated_by)
        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Assumption {assumption_id} not found",
            )
        doc = await self.repo.get_raw(hara_study_id)
        return self._doc_to_response(doc)

    async def delete_assumption(
        self,
        hara_study_id: str,
        assumption_id: str,
        updated_by:    Optional[str] = None,
    ) -> VehicleInfoResponse:
        result = await self.repo.delete_assumption(hara_study_id, assumption_id, updated_by)
        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Assumption {assumption_id} not found",
            )
        doc = await self.repo.get_raw(hara_study_id)
        return self._doc_to_response(doc)