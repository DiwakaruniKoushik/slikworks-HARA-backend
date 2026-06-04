# app/services/machine_limits_service.py

"""
Business logic for ISO 12100 "Machine Limits" — four categorized limit tables
(use / space / time / other) stored as a single document per HARA study in
`hara_machine_limits`.

Mirrors the machine-info service shape: one Mongo doc per study holding a flat
list of categorized limits. The router filters by category on read.
"""

import io
from datetime import datetime
from typing import List, Optional

import pandas as pd
from bson import ObjectId
from fastapi import HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.machine_limits import (
    MachineLimitCreate,
    MachineLimitUpdate,
)


class MachineLimitsService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db.hara_machine_limits

    # =========================================================================
    # RESPONSE HELPER
    # =========================================================================

    def _shape(self, doc: dict) -> dict:
        limits = doc.get("limits") or []
        return {
            "id":          str(doc.get("_id", "")),
            "haraStudyId": doc.get("hara_study_id"),
            "limits": [
                {
                    "limitId":     lim.get("limit_id", ""),
                    "description": lim.get("description", ""),
                    "category":    lim.get("category"),
                    "createdAt":   lim.get("created_at").isoformat()
                                   if hasattr(lim.get("created_at"), "isoformat")
                                   else str(lim.get("created_at", "")),
                }
                for lim in limits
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
    # LIMITS — CRUD
    # =========================================================================

    async def add_limit(
        self,
        hara_study_id: str,
        data: MachineLimitCreate,
        updated_by: Optional[str] = None,
    ) -> dict:
        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        limits = (doc.get("limits") if doc else None) or []

        limits.append({
            "limit_id":    str(ObjectId()),
            "description": data.description,
            "category":    data.category,
            "created_at":  now,
        })

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {
                "$set": {
                    "limits":     limits,
                    "updated_by": updated_by,
                    "updated_at": now,
                },
                "$setOnInsert": {
                    "hara_study_id": hara_study_id,
                    "created_at":    now,
                },
            },
            upsert=True,
        )

        return self._shape(await self.col.find_one({"hara_study_id": hara_study_id}))

    async def update_limit(
        self,
        hara_study_id: str,
        limit_id: str,
        data: MachineLimitUpdate,
        updated_by: Optional[str] = None,
    ) -> dict:
        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        limits = (doc.get("limits") if doc else None) or []

        found = False
        for lim in limits:
            if lim.get("limit_id") == limit_id:
                if data.description is not None:
                    lim["description"] = data.description
                if data.category is not None:
                    lim["category"] = data.category
                found = True
                break

        if not found:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Limit {limit_id} not found",
            )

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {"$set": {
                "limits":     limits,
                "updated_by": updated_by,
                "updated_at": now,
            }},
        )

        return self._shape(await self.col.find_one({"hara_study_id": hara_study_id}))

    async def delete_limit(
        self,
        hara_study_id: str,
        limit_id: str,
        updated_by: Optional[str] = None,
    ) -> dict:
        now = datetime.utcnow()
        doc = await self.col.find_one({"hara_study_id": hara_study_id})
        limits = (doc.get("limits") if doc else None) or []

        remaining = [lim for lim in limits if lim.get("limit_id") != limit_id]
        if len(remaining) == len(limits):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Limit {limit_id} not found",
            )

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {"$set": {
                "limits":     remaining,
                "updated_by": updated_by,
                "updated_at": now,
            }},
        )

        return self._shape(await self.col.find_one({"hara_study_id": hara_study_id}))

    # =========================================================================
    # LIMITS — BULK ADD (excel / image / json uploads)
    # =========================================================================

    async def bulk_add_limits(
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
        limits = (doc.get("limits") if doc else None) or []

        for description in cleaned:
            limits.append({
                "limit_id":    str(ObjectId()),
                "description": description,
                "category":    category,
                "created_at":  now,
            })

        await self.col.update_one(
            {"hara_study_id": hara_study_id},
            {
                "$set": {
                    "limits":     limits,
                    "updated_by": updated_by,
                    "updated_at": now,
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
