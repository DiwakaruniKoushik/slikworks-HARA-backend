from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional, List
from datetime import datetime
from app.models.architecture import ArchitectureInDB, ArchitectureCreate, ArchitectureUpdate


class ArchitectureRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.collection = db["hara_architectures"]

    async def create(self, architecture: ArchitectureCreate) -> ArchitectureInDB:
        doc = architecture.model_dump()
        doc["uploaded_at"] = datetime.utcnow()
        doc["updated_at"]  = datetime.utcnow()
        result = await self.collection.insert_one(doc)
        doc["_id"] = result.inserted_id
        return ArchitectureInDB(**doc)

    async def get_by_id(self, architecture_id: str, include_file_data: bool = False) -> Optional[ArchitectureInDB]:
        if not ObjectId.is_valid(architecture_id):
            return None
        projection = None if include_file_data else {"file_data": 0}
        doc = await self.collection.find_one({"_id": ObjectId(architecture_id)}, projection)
        return ArchitectureInDB(**doc) if doc else None

    async def get_by_study_id(self, hara_study_id: str, include_file_data: bool = False) -> List[ArchitectureInDB]:
        projection = None if include_file_data else {"file_data": 0}
        cursor = self.collection.find({"hara_study_id": hara_study_id}, projection).sort("uploaded_at", -1)
        return [ArchitectureInDB(**doc) for doc in await cursor.to_list(length=None)]

    async def update(self, architecture_id: str, update_data: ArchitectureUpdate) -> Optional[ArchitectureInDB]:
        if not ObjectId.is_valid(architecture_id):
            return None
        changes = {k: v for k, v in update_data.model_dump().items() if v is not None}
        if changes:
            changes["updated_at"] = datetime.utcnow()
            await self.collection.update_one({"_id": ObjectId(architecture_id)}, {"$set": changes})
        return await self.get_by_id(architecture_id)

    async def toggle_visibility(self, architecture_id: str, is_visible: bool) -> Optional[ArchitectureInDB]:
        if not ObjectId.is_valid(architecture_id):
            return None
        await self.collection.update_one(
            {"_id": ObjectId(architecture_id)},
            {"$set": {"is_visible": is_visible, "updated_at": datetime.utcnow()}},
        )
        return await self.get_by_id(architecture_id)

    async def delete(self, architecture_id: str) -> bool:
        if not ObjectId.is_valid(architecture_id):
            return False
        result = await self.collection.delete_one({"_id": ObjectId(architecture_id)})
        return result.deleted_count > 0

    async def get_visible_by_study_id(self, hara_study_id: str) -> Optional[ArchitectureInDB]:
        doc = await self.collection.find_one({"hara_study_id": hara_study_id, "is_visible": True})
        return ArchitectureInDB(**doc) if doc else None