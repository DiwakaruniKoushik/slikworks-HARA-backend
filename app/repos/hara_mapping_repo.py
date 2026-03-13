# app/repos/hara_mapping_repo.py

from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional, List
from datetime import datetime

from app.models.hara_mappings import HaraMappingCreate, HaraMappingInDB

class HaraMappingRepository: 
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db["hara_mappings"]
        
    # --------------Helpers---------------
    
    def _to_model(self, doc:dict) -> HaraMappingInDB:
        return HaraMappingInDB.model_validate(doc)    
    
    
    #--------------Read------------------
    
    async def get_by_study(self, hara_study_id: str) -> List[HaraMappingInDB]:
        cursor = self.col.find({"hara_study_id": hara_study_id})
        return [self._to_model(d) async for d in cursor]
    
    async def get_by_hazard(
        self, 
        hara_study_id: str,
        hazard_id: str
    ) -> Optional[HaraMappingInDB]:
        doc = await self.col.find_one({
            "hara_study_id": hara_study_id,
            "hazard_id": hazard_id
        })
        return self._to_model(doc) if doc else None
    
    #--------------Write-----------------
    
    async def upsert(self, data: HaraMappingCreate) -> HaraMappingInDB:
        """
        Upsert by (hara_study_id, hazard_id).
        If mapping exists → update OS list and updated_at.
        If not → create new document.
        """
        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {
                "hara_study_id": data.hara_study_id,
                "hazard_id": data.hazard_id
            },
            {
                "$set": {
                    "operating_scenario_ids": data.operating_scenario_ids,
                    "updated_at": now,
                    "updated_by": data.updated_by,
                },
                "$setOnInsert": {
                    "project_id": data.project_id,
                    "hara_study_id": data.hara_study_id,
                    "hazard_id": data.hazard_id,
                    "created_at": now,
                },
            },
            upsert=True,
            return_document=True
        )
        
        return self._to_model(result)
    
    async def delete_by_hazard(self, hara_study_id: str, hazard_id: str) -> bool:
        result = await self.col.delete_one({
            "hara_study_id": hara_study_id,
            "hazard_id": hazard_id
        })
        return result.deleted_count > 0
    
    async def delete_by_study(self, hara_study_id: str) -> int:
        """Cascade delete — called when a HARA study is deleted."""
        result = await self.col.delete_many({
            "hara_study_id": hara_study_id
        })
        return result.deleted_count
    
    async def remove_os_from_all_mappings(self, hara_study_id: str, os_id: str) -> int:
        """Remove a deleted OS ID from every mapping in the study"""
        result = await self.col.update_many(
            {"hara_study_id": hara_study_id, "operating_scenarios_id": os_id},
            {"$pull": {"operating_scenario_ids": os_id}}
        )
        return result.modified_count
    