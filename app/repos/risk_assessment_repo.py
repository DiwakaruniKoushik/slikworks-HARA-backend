from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional, List
from datetime import datetime

from app.models.risk_assessment import RiskAssessmentInDB, RiskAssessmentCreate, RiskAssessmentCommentInDB


class RiskAssessmentRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.collection = db["hara_risk_assessments"]

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_model(self, doc: dict) -> RiskAssessmentInDB:
        return RiskAssessmentInDB(**doc)

    # ── Write ─────────────────────────────────────────────────────────────────

    async def create(self, data: RiskAssessmentCreate) -> RiskAssessmentInDB:
        doc = data.model_dump()
        doc["created_at"] = datetime.utcnow()
        doc["updated_at"] = datetime.utcnow()
        result = await self.collection.insert_one(doc)
        doc["_id"] = result.inserted_id
        return self._to_model(doc)

    async def update_fields(
        self, assessment_id: str, changes: dict
    ) -> Optional[RiskAssessmentInDB]:
        if not ObjectId.is_valid(assessment_id):
            return None
        changes["updated_at"] = datetime.utcnow()
        await self.collection.update_one(
            {"_id": ObjectId(assessment_id)},
            {"$set": changes},
        )
        return await self.get_by_id(assessment_id)

    async def add_comment(
        self, assessment_id: str, comment: RiskAssessmentCommentInDB
    ) -> Optional[RiskAssessmentInDB]:
        if not ObjectId.is_valid(assessment_id):
            return None
        result = await self.collection.find_one_and_update(
            {"_id": ObjectId(assessment_id)},
            {
                "$push": {"comments": comment.model_dump()},
                "$set":  {"updated_at": datetime.utcnow()},
            },
            return_document=True,
        )
        return self._to_model(result) if result else None

    async def update_comments(
        self, assessment_id: str, comments: List[dict]
    ) -> Optional[RiskAssessmentInDB]:
        if not ObjectId.is_valid(assessment_id):
            return None
        result = await self.collection.find_one_and_update(
            {"_id": ObjectId(assessment_id)},
            {"$set": {"comments": comments, "updated_at": datetime.utcnow()}},
            return_document=True,
        )
        return self._to_model(result) if result else None

    async def delete(self, assessment_id: str) -> bool:
        if not ObjectId.is_valid(assessment_id):
            return False
        result = await self.collection.delete_one({"_id": ObjectId(assessment_id)})
        return result.deleted_count > 0

    async def delete_by_study(self, hara_study_id: str) -> int:
        result = await self.collection.delete_many({"hara_study_id": hara_study_id})
        return result.deleted_count

    async def delete_by_hazard(self, hara_study_id: str, hazard_id: str) -> int:
        result = await self.collection.delete_many({
            "hara_study_id": hara_study_id,
            "hazard_id":     hazard_id,
        })
        return result.deleted_count

    async def delete_by_scenario(self, hara_study_id: str, scenario_id: str) -> int:
        result = await self.collection.delete_many({
            "hara_study_id": hara_study_id,
            "scenario_id":   scenario_id,
        })
        return result.deleted_count

    # ── Read ──────────────────────────────────────────────────────────────────

    async def get_by_id(self, assessment_id: str) -> Optional[RiskAssessmentInDB]:
        if not ObjectId.is_valid(assessment_id):
            return None
        doc = await self.collection.find_one({"_id": ObjectId(assessment_id)})
        return self._to_model(doc) if doc else None

    async def get_by_study(self, hara_study_id: str) -> List[RiskAssessmentInDB]:
        cursor = self.collection.find({"hara_study_id": hara_study_id})
        return [self._to_model(doc) for doc in await cursor.to_list(length=None)]

    async def get_by_hazard_scenario(
        self, hara_study_id: str, hazard_id: str, scenario_id: str
    ) -> Optional[RiskAssessmentInDB]:
        doc = await self.collection.find_one({
            "hara_study_id": hara_study_id,
            "hazard_id":     hazard_id,
            "scenario_id":   scenario_id,
        })
        return self._to_model(doc) if doc else None

    async def count_by_study(self, hara_study_id: str) -> int:
        return await self.collection.count_documents({"hara_study_id": hara_study_id})

    async def get_next_safety_goal_sequence(self, hara_study_id: str) -> int:
        cursor = self.collection.find(
            {"hara_study_id": hara_study_id, "safety_goal_id": {"$ne": None}},
            {"safety_goal_id": 1}
        )
        docs = await cursor.to_list(length=None)
        if not docs:
            return 1
        numbers = []
        for doc in docs:
            sg_id = doc.get("safety_goal_id", "")
            if sg_id and sg_id.startswith("SG-"):
                try:
                    numbers.append(int(sg_id.split("-")[1]))
                except (IndexError, ValueError):
                    pass
        return max(numbers) + 1 if numbers else 1

    async def get_existing_safety_goals(self, hara_study_id: str) -> list[dict]:
        cursor = self.collection.find(
            {
                "hara_study_id":  hara_study_id,
                "safety_goal_id": {"$ne": None},
                "safety_goal":    {"$ne": None},
                "not_applicable": {"$ne": True},
            },
            {"safety_goal_id": 1, "safety_goal": 1, "safe_state": 1}
        )
        docs = await cursor.to_list(length=None)
        seen: dict[str, dict] = {}
        for doc in docs:
            sg_id = doc.get("safety_goal_id")
            if sg_id and sg_id not in seen:
                seen[sg_id] = {
                    "safety_goal_id": sg_id,
                    "safety_goal":    doc.get("safety_goal"),
                    "safe_state":     doc.get("safe_state"),
                }
        return sorted(seen.values(), key=lambda x: x["safety_goal_id"])

    async def propagate_safe_state(
        self,
        hara_study_id: str,
        safety_goal_id: str,
        safe_state: str | None,
    ) -> int:
        """
        Write the same safe_state to every assessment in this study
        that shares the given safety_goal_id.
        """
        result = await self.collection.update_many(
            {
                "hara_study_id":  hara_study_id,
                "safety_goal_id": safety_goal_id,
            },
            {"$set": {                          # ← was "set" (bug fix)
                "safe_state": safe_state,
                "updated_at": datetime.utcnow(),
            }},
        )
        return result.modified_count

    async def propagate_safety_goal_text(
        self,
        hara_study_id: str,
        safety_goal_id: str,
        new_text: str,
    ) -> int:
        """
        Update safety_goal text on every assessment sharing the same
        safety_goal_id within this study.  Called when the user edits
        an existing goal's wording in the drawer.
        """
        result = await self.collection.update_many(
            {
                "hara_study_id":  hara_study_id,
                "safety_goal_id": safety_goal_id,
            },
            {"$set": {
                "safety_goal": new_text,
                "updated_at":  datetime.utcnow(),
            }},
        )
        return result.modified_count

    # ── Bulk ops ──────────────────────────────────────────────────────────────

    async def bulk_remap_safety_goals(
        self,
        hara_study_id: str,
        remap: dict,  # {old_sg_id: {"new_id": str, "new_text": str, "new_safe_state": str|None}}
    ) -> int:
        updated = 0
        for old_id, target in remap.items():
            result = await self.collection.update_many(
                {
                    "hara_study_id":  hara_study_id,
                    "safety_goal_id": old_id,
                },
                {"$set": {
                    "safety_goal_id": target["new_id"],
                    "safety_goal":    target["new_text"],
                    "safe_state":     target.get("new_safe_state"),
                    "updated_at":     datetime.utcnow(),
                }}
            )
            updated += result.modified_count
        return updated
    
    
    
    # --- Exposure-driven ASIL recompute ------
    
    async def recompute_asil_for_scenario(
        self,
        hara_study_id: str,
        scenario_id:   str,
        new_exposure:  str,
    ) -> int:
        """
        Recompute and persist ASIL for all generated assessments tied to a
        specific scenario when its exposure level changes.
 
        Skips:
        - N/A assessments
        - Assessments missing severity or controllability (not yet generated)
 
        Returns the number of documents updated.
        """
        from app.models.risk_assessment import compute_asil
 
        cursor = self.collection.find({
            "hara_study_id":   hara_study_id,
            "scenario_id":     scenario_id,
            "not_applicable":  {"$ne": True},
            "severity":        {"$ne": None},
            "controllability": {"$ne": None},
        })
        docs = await cursor.to_list(length=None)
 
        updated = 0
        for doc in docs:
            s = doc.get("severity")
            c = doc.get("controllability")
            if not s or not c:
                continue
            new_asil = compute_asil(new_exposure, s, c)
            await self.collection.update_one(
                {"_id": doc["_id"]},
                {"$set": {
                    "asil":       new_asil,
                    "exposure":   new_exposure,
                    "updated_at": datetime.utcnow(),
                }},
            )
            updated += 1
 
        return updated
    