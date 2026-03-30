from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional
from datetime import datetime

from app.models.vehicle_info import VehicleInfoInDB, VehicleInfoUpdate, VehicleInfoResponse

class VehicleInfoRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.collection = db["hara_vehicle_info"]
        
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
                    "created_at": datetime.utcnow()    
                }, 
            },
            upsert=True
        )
        
        return await self.get_by_study_id(hara_study_id)
    
    
    async def get_by_study_id(self, hara_study_id: str) -> Optional[VehicleInfoInDB]:
        doc = await self.collection.find_one({"hara_study_id": hara_study_id})
        return VehicleInfoInDB(**doc) if doc else None

    async def delete_by_study_id(self, hara_study_id: str) -> bool:
        result = await self.collection.delete_one({"hara_study_id": hara_study_id})
        return result.deleted_count > 0
        