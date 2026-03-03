# app/repos/hara_data_repo.py

from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional, List
from datetime import datetime

from app.models.hara_data import (
    OperatingScenarioInDB,
    OperatingScenarioUpdate,
    HaraHazardInDB,
    HaraHazardUpdate,
)


# =============================================================================
# OPERATING SCENARIO REPOSITORY
# Collection: hara_operating_scenarios
# =============================================================================

class OperatingScenarioRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db["hara_operating_scenarios"]

    # ── helpers ──────────────────────────────────────────────────────────────

    def _to_model(self, doc: dict) -> OperatingScenarioInDB:
        doc["_id"] = doc.get("_id")
        return OperatingScenarioInDB.model_validate(doc)

    # ── read ─────────────────────────────────────────────────────────────────

    async def get_by_id(self, scenario_id: str) -> Optional[OperatingScenarioInDB]:
        doc = await self.col.find_one({"_id": ObjectId(scenario_id)})
        return self._to_model(doc) if doc else None

    async def get_by_study(self, hara_study_id: str) -> List[OperatingScenarioInDB]:
        cursor = self.col.find({"hara_study_id": hara_study_id}).sort("created_at", 1)
        return [self._to_model(d) async for d in cursor]

    async def get_by_scenario_id(
        self,
        hara_study_id: str,
        operating_scenario_id: str,
    ) -> Optional[OperatingScenarioInDB]:
        doc = await self.col.find_one({
            "hara_study_id": hara_study_id,
            "operating_scenario_id": operating_scenario_id,
        })
        return self._to_model(doc) if doc else None

    # ── write ─────────────────────────────────────────────────────────────────

    async def create(self, doc: dict) -> OperatingScenarioInDB:
        result = await self.col.insert_one(doc)
        created = await self.col.find_one({"_id": result.inserted_id})
        return self._to_model(created)

    async def bulk_create(self, docs: List[dict]) -> List[OperatingScenarioInDB]:
        if not docs:
            return []
        result = await self.col.insert_many(docs)
        cursor = self.col.find({"_id": {"$in": result.inserted_ids}})
        return [self._to_model(d) async for d in cursor]

    async def update(
        self,
        scenario_id: str,
        data: OperatingScenarioUpdate,
    ) -> Optional[OperatingScenarioInDB]:
        updates = data.model_dump(exclude_none=True, by_alias=False)
        if not updates:
            return await self.get_by_id(scenario_id)

        # Remap aliased fields to their snake_case DB names
        field_map = {
            "operatingScenarioId": "operating_scenario_id",
            "exposureRationale":   "exposure_rationale",
        }
        updates = {field_map.get(k, k): v for k, v in updates.items()}
        updates["updated_at"] = datetime.utcnow()

        await self.col.update_one(
            {"_id": ObjectId(scenario_id)},
            {"$set": updates},
        )
        return await self.get_by_id(scenario_id)

    async def delete(self, scenario_id: str) -> bool:
        result = await self.col.delete_one({"_id": ObjectId(scenario_id)})
        return result.deleted_count > 0

    async def delete_by_study(self, hara_study_id: str) -> int:
        result = await self.col.delete_many({"hara_study_id": hara_study_id})
        return result.deleted_count


# =============================================================================
# HARA HAZARD REPOSITORY
# Collection: hara_hazards
# =============================================================================

class HaraHazardRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db["hara_hazards"]

    # ── helpers ──────────────────────────────────────────────────────────────

    def _to_model(self, doc: dict) -> HaraHazardInDB:
        doc["_id"] = doc.get("_id")
        return HaraHazardInDB.model_validate(doc)

    # ── read ─────────────────────────────────────────────────────────────────

    async def get_by_id(self, hazard_id: str) -> Optional[HaraHazardInDB]:
        doc = await self.col.find_one({"_id": ObjectId(hazard_id)})
        return self._to_model(doc) if doc else None

    async def get_by_study(self, hara_study_id: str) -> List[HaraHazardInDB]:
        cursor = self.col.find({"hara_study_id": hara_study_id}).sort("created_at", 1)
        return [self._to_model(d) async for d in cursor]

    async def get_by_hazard_id(
        self,
        hara_study_id: str,
        hazard_id: str,
    ) -> Optional[HaraHazardInDB]:
        doc = await self.col.find_one({
            "hara_study_id": hara_study_id,
            "hazard_id": hazard_id,
        })
        return self._to_model(doc) if doc else None

    async def get_by_source_hazop(
        self,
        hara_study_id: str,
        source_hazop_study_id: str,
    ) -> List[HaraHazardInDB]:
        """Return all hazards imported from a specific HAZOP study."""
        cursor = self.col.find({
            "hara_study_id": hara_study_id,
            "source_hazop_study_id": source_hazop_study_id,
        })
        return [self._to_model(d) async for d in cursor]

    async def get_by_source_hazard_object_id(
        self,
        hara_study_id: str,
        source_hazard_object_id: str,
    ) -> Optional[HaraHazardInDB]:
        """
        Find an existing HARA hazard that was imported from a specific
        HAZOP hazard document. Used for duplicate-checking on re-import.
        """
        doc = await self.col.find_one({
            "hara_study_id": hara_study_id,
            "source_hazard_object_id": source_hazard_object_id,
        })
        return self._to_model(doc) if doc else None

    # ── write ─────────────────────────────────────────────────────────────────

    async def create(self, doc: dict) -> HaraHazardInDB:
        result = await self.col.insert_one(doc)
        created = await self.col.find_one({"_id": result.inserted_id})
        return self._to_model(created)

    async def bulk_create(self, docs: List[dict]) -> List[HaraHazardInDB]:
        if not docs:
            return []
        result = await self.col.insert_many(docs)
        cursor = self.col.find({"_id": {"$in": result.inserted_ids}})
        return [self._to_model(d) async for d in cursor]

    async def update(
        self,
        hazard_object_id: str,
        data: HaraHazardUpdate,
    ) -> Optional[HaraHazardInDB]:
        updates = data.model_dump(exclude_none=True, by_alias=False)
        if not updates:
            return await self.get_by_id(hazard_object_id)

        field_map = {"hazardId": "hazard_id"}
        updates = {field_map.get(k, k): v for k, v in updates.items()}
        updates["updated_at"] = datetime.utcnow()

        await self.col.update_one(
            {"_id": ObjectId(hazard_object_id)},
            {"$set": updates},
        )
        return await self.get_by_id(hazard_object_id)

    async def mark_out_of_sync(self, hara_study_id: str, source_hazard_object_id: str):
        """
        Called when the source HAZOP hazard changes.
        Marks the snapshot as stale so the UI can show a sync warning.
        """
        await self.col.update_many(
            {
                "hara_study_id": hara_study_id,
                "source_hazard_object_id": source_hazard_object_id,
            },
            {"$set": {"is_synced": False, "updated_at": datetime.utcnow()}},
        )

    async def delete(self, hazard_object_id: str) -> bool:
        result = await self.col.delete_one({"_id": ObjectId(hazard_object_id)})
        return result.deleted_count > 0

    async def delete_by_study(self, hara_study_id: str) -> int:
        result = await self.col.delete_many({"hara_study_id": hara_study_id})
        return result.deleted_count