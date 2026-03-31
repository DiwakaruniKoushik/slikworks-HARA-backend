from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional
from datetime import datetime

from app.models.vehicle_info import VehicleInfoInDB, VehicleInfoUpdate, Assumption, AssumptionResponse, AssumptionCreate, AssumptionUpdate, VehicleInfoResponse

class VehicleInfoRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.collection = db["hara_vehicle_info"]
        
    # ── Assumption sequence ───────────────────────────────────────────────────
    
    async def _get_next_assumption_sequence(self, hara_study_id: str) -> int:    
        doc = await self.collection.find_one(
            {"hara_study_id": hara_study_id},
            {"assumptions": 1}
        )
        if not doc or not doc.get("assumptions"):
            return 1
        numbers = []
        for a in doc["assumptions"]:
            aid = a.get("assumption_id", "")
            if aid and aid.startswith("AS-"):
                try:
                    numbers.append(int(aid.split("-")[1]))
                except (IndexError, ValueError):
                    pass
        
        return max(numbers) + 1 if numbers else 1
    
    # ── Vehicle info upsert ───────────────────────────────────────────────────
            
    async def upsert(
        self, 
        hara_study_id: str,
        update_data: VehicleInfoUpdate,
        updated_by: Optional[str] = None,
    ) -> VehicleInfoInDB:
        changes = {}
        
        # Only include fields that were explicitly provided
        if update_data.vehicle_type is not None:
            changes["vehicle_type"] = update_data.vehicle_type
        if update_data.automation_type is not None:
            changes["automation_type"] = update_data.automation_type
        if update_data.max_acceleration is not None:
            changes["max_acceleration"] = update_data.max_acceleration
        if update_data.max_deceleration is not None:
            changes["max_deceleration"] = update_data.max_deceleration
        if update_data.max_speed is not None:
            changes["max_speed"] = update_data.max_speed
        if update_data.steering_capability is not None:
            # Only update the subfields that were provided
            if update_data.steering_capability.velocity_ms is not None:
                changes["steering_capability.velocity_ms"] = update_data.steering_capability.velocity_ms
            if update_data.steering_capability.steering_angle_deg is not None:
                changes["steering_capability.steering_angle_deg"] = update_data.steering_capability.steering_angle_deg
                
        changes["updated_at"] = datetime.utcnow()
        if updated_by:
            changes["updated_by"] = updated_by
            
        await self.collection.update_one(
            {"hara_study_id": hara_study_id},
            {
                "$set": changes,
                "$setOnInsert": {
                    "hara_study_id": hara_study_id,
                    "assumptions": [],
                    "created_at": datetime.utcnow()    
                }, 
            },
            upsert=True
        )
        
        return await self.get_by_study_id(hara_study_id)
    
    # ── Assumption CRUD ───────────────────────────────────────────────────────
    
    async def add_assumption(
        self, 
        hara_study_id: str,
        data: AssumptionCreate,
        updated_by: Optional[str] = None
    ) -> Optional[VehicleInfoInDB]:
        
        seq = await self._get_next_assumption_sequence(hara_study_id)
        assumption = {
            "assumption_id": f"AS-{seq:03d}",
            "description": data.description,
            "created_at": datetime.utcnow(),
        }
        
        result = await self.collection.find_one_and_update(
            {"hara_study_id": hara_study_id},
            {
                "$push": {"assumptions": assumption},
                "$set":  {
                    "updated_at": datetime.utcnow(),
                    **({"updated_by": updated_by} if updated_by else {}),
                },
            },
            upsert=True,
            return_document=True,
        )
        return VehicleInfoInDB(**result) if result else None
    
    async def update_assumption(
        self,
        hara_study_id: str,
        assumption_id: str,
        data:          AssumptionUpdate,
        updated_by:    Optional[str] = None,
    ) -> Optional[VehicleInfoInDB]:
        result = await self.collection.find_one_and_update(
            {
                "hara_study_id":              hara_study_id,
                "assumptions.assumption_id":  assumption_id,
            },
            {
                "$set": {
                    "assumptions.$.description": data.description,
                    "updated_at":                datetime.utcnow(),
                    **({"updated_by": updated_by} if updated_by else {}),
                },
            },
            return_document=True,
        )
        return VehicleInfoInDB(**result) if result else None

    async def delete_assumption(
        self,
        hara_study_id: str,
        assumption_id: str,
        updated_by:    Optional[str] = None,
    ) -> Optional[VehicleInfoInDB]:
        result = await self.collection.find_one_and_update(
            {"hara_study_id": hara_study_id},
            {
                "$pull": {"assumptions": {"assumption_id": assumption_id}},
                "$set":  {
                    "updated_at": datetime.utcnow(),
                    **({"updated_by": updated_by} if updated_by else {}),
                },
            },
            return_document=True,
        )
        return VehicleInfoInDB(**result) if result else None
    
    async def get_by_study_id(self, hara_study_id: str) -> Optional[VehicleInfoInDB]:
        doc = await self.collection.find_one({"hara_study_id": hara_study_id})
        if not doc:
            return None
        # Ensure assumptions is present and is a list
        if "assumptions" not in doc or doc["assumptions"] is None:
            doc["assumptions"] = []
        return VehicleInfoInDB(**doc)
    
    async def get_raw(self, hara_study_id: str) -> Optional[dict]:
        return await self.collection.find_one({"hara_study_id": hara_study_id})

    async def delete_by_study_id(self, hara_study_id: str) -> bool:
        result = await self.collection.delete_one({"hara_study_id": hara_study_id})
        if result and ("assumptions" not in result or result["assumptions"] is None):
            result["assumptions"] = []
        return VehicleInfoInDB(**result) if result else None
        