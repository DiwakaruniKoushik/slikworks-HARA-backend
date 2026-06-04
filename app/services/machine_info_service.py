# app/services/machine_info_service.py

"""
Business logic for ISO 12100 "Machine Information" — four categorized assumption
tables stored as a single document per HARA study in `hara_machine_info`.

Modeled on the vehicle-info assumptions pattern: one Mongo doc per study holding a
flat list of categorized assumptions. The router filters by category on read.
"""

import io
from datetime import datetime
from typing import List, Optional

import pandas as pd
from bson import ObjectId
from fastapi import HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.machine_info import (
    MachineAssumptionCreate,
    MachineAssumptionUpdate,
)


class MachineInfoService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db.hara_machine_info

    # =========================================================================
    # RESPONSE HELPER
    # =========================================================================

    def _shape(self, doc: dict) -> dict:
        assumptions = doc.get("assumptions") or []
        return {
            "id":          str(doc.get("_id", "")),
            "haraStudyId": doc.get("hara_study_id"),
            "assumptions": [
                {
                    "assumptionId": a.get("assumption_id", ""),
                    "description":  a.get("description", ""),
                    "category":     a.get("category"),
                    "createdAt":    a.get("created_at").isoformat()
                                    if hasattr(a.get("created_at"), "isoformat")
                                    else str(a.get("created_at", "")),
                }
                for a in assumptions
            ],
            "updatedBy": doc.get("updated_by"),
            "createdAt": doc.get("created_at"),
            "updatedAt": doc.get("updated_at"),
        }

    # =========================================================================
    # READ
    # =========================================================================

    async def get(self, hara_study_id: str) -> Optional[dict]:
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        if not doc:
            return None
        return self._shape(doc)

    # =========================================================================
    # ASSUMPTIONS — CRUD
    # =========================================================================

    async def add_assumption(
        self,
        hara_study_id: str,
        data: MachineAssumptionCreate,
        updated_by: Optional[str] = None,
    ) -> dict:
        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        assumptions = (doc.get("assumptions") if doc else None) or []

        assumptions.append({
            "assumption_id": str(ObjectId()),
            "description":   data.description,
            "category":      data.category,
            "created_at":    now,
        })

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {
                "$set": {
                    "assumptions": assumptions,
                    "updated_by":  updated_by,
                    "updated_at":  now,
                },
                "$setOnInsert": {
                    "hara_study_id": hara_study_id,
                    "created_at":    now,
                },
            },
            upsert=True,
        )

        return self._shape(await self.col.find_one({"hara_study_id": hara_study_id}))

    async def update_assumption(
        self,
        hara_study_id: str,
        assumption_id: str,
        data: MachineAssumptionUpdate,
        updated_by: Optional[str] = None,
    ) -> dict:
        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        assumptions = (doc.get("assumptions") if doc else None) or []

        found = False
        for a in assumptions:
            if a.get("assumption_id") == assumption_id:
                if data.description is not None:
                    a["description"] = data.description
                if data.category is not None:
                    a["category"] = data.category
                found = True
                break

        if not found:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Assumption {assumption_id} not found",
            )

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {"$set": {
                "assumptions": assumptions,
                "updated_by":  updated_by,
                "updated_at":  now,
            }},
        )

        return self._shape(await self.col.find_one({"hara_study_id": hara_study_id}))

    async def delete_assumption(
        self,
        hara_study_id: str,
        assumption_id: str,
        updated_by: Optional[str] = None,
    ) -> dict:
        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        assumptions = (doc.get("assumptions") if doc else None) or []

        remaining = [a for a in assumptions if a.get("assumption_id") != assumption_id]
        if len(remaining) == len(assumptions):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Assumption {assumption_id} not found",
            )

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {"$set": {
                "assumptions": remaining,
                "updated_by":  updated_by,
                "updated_at":  now,
            }},
        )

        return self._shape(await self.col.find_one({"hara_study_id": hara_study_id}))

    # =========================================================================
    # ASSUMPTIONS — BULK ADD (excel / image / json uploads)
    # =========================================================================

    async def bulk_add_assumptions(
        self,
        hara_study_id: str,
        descriptions: List[str],
        category: str,
        updated_by: Optional[str] = None,
    ) -> int:
        cleaned = [d.strip() for d in descriptions if d and d.strip()]
        if not cleaned:
            return 0

        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        assumptions = (doc.get("assumptions") if doc else None) or []

        for description in cleaned:
            assumptions.append({
                "assumption_id": str(ObjectId()),
                "description":   description,
                "category":      category,
                "created_at":    now,
            })

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {
                "$set": {
                    "assumptions": assumptions,
                    "updated_by":  updated_by,
                    "updated_at":  now,
                },
                "$setOnInsert": {
                    "hara_study_id": hara_study_id,
                    "created_at":    now,
                },
            },
            upsert=True,
        )

        return len(cleaned)

    # =========================================================================
    # EXCEL PARSING
    # =========================================================================

    async def parse_descriptions_excel(self, file_bytes: bytes) -> List[str]:
        try:
            df = pd.read_excel(io.BytesIO(file_bytes))
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not read Excel file: {e}",
            )

        df.columns = [str(c).strip().lower() for c in df.columns]
        df.dropna(how="all", inplace=True)

        if df.empty or len(df.columns) == 0:
            return []

        col = "description" if "description" in df.columns else df.columns[0]

        descriptions: List[str] = []
        for value in df[col].tolist():
            if pd.isna(value):
                continue
            text = str(value).strip()
            if text:
                descriptions.append(text)

        return descriptions
