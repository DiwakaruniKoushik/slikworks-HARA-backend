from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import Optional, List
from datetime import datetime

from app.models.risk_assessment import RiskAssessmentInDB, RiskAssessmentCreate, RiskAssessmentCommentInDB



class RiskAssessmentRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.collection = db["hara_risk_assessments"]
        
    #-------helpers--------------------------------------------
    
    def _to_model(self, doc: dict) -> RiskAssessmentInDB:
        return RiskAssessmentInDB(**doc)
    
    #-------write---------------------------------------------
    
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
                "$set" : {"updated-at": datetime.utcnow()},    
            },
            return_document = True,
        )
        return self._to_model(result) if result else None
    
    async def update_comments(
        self, assessment_id: str, comments: List[dict]
    ) -> Optional[RiskAssessmentInDB]:
        if not ObjectId.is_valid(assessment_id):
            return None
        result = await self.collection.find_one_and_update(
            {"_id": ObjectId(assessment_id)},
            {
                "$set": {"comments": comments, "updated_at": datetime.utcnow()}
            },
            return_document=True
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
    
    #-------read---------------------------------------------
    
    async def get_by_id(self, assessment_id: str) -> Optional[RiskAssessmentInDB]:
        if not ObjectId.is_valid(assessment_id):
            return None
        
        doc = await self.collection.find_one({"_id": ObjectId(assessment_id)})
        return self._to_model(doc) if doc else None
    
    async def get_by_study(self, hara_study_id: str) -> List[RiskAssessmentInDB]:
        cursor = self.collection.find({"hara_study_id": hara_study_id})
        return [self._to_model(doc) for doc in await cursor.to_list(length = None)]
    
    async def get_by_hazard_scenario(
        self, hara_study_id: str, hazard_id: str, scenario_id: str
    ) -> Optional[RiskAssessmentInDB]:
        doc = await self.collection.find_one({
            "hara_study_id":hara_study_id,
            "hazard_id": hazard_id,
            "scenario_id": scenario_id
        })
        
        return self._to_model(doc) if doc else None
    
    async def count_by_study(self, hara_study_id: str) -> int:
        return await self.collection.count_documents({"hara_study_id": hara_study_id})
    
    async def get_next_safety_goal_sequence(self, hara_study_id: str) -> int:
        """
        Returns the next global safety goal sequence number for this study.
        Scans existing docs to find highest SG-XXX number already used.
        """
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