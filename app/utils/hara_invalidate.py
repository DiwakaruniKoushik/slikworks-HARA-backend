"""
Shared helper for marking a HARA study as needing reverification.
Called from any mutation endpoint that changes inputs the verify pipeline
consumes (vehicle info, assumptions, hazards, scenarios, mappings).

The MongoDB filter ensures first-time data setup (before any verify has run)
is NOT flagged as stale — there's nothing to invalidate yet.
"""

from bson import ObjectId
from datetime import datetime
from motor.motor_asyncio import AsyncIOMotorDatabase

async def invalidate_verification(db: AsyncIOMotorDatabase, hara_study_id: str) -> None:
    await db.hara_studies.update_one(
        {
            "_id": ObjectId(hara_study_id),
            "last_verified_at": {"$exists": True, "$ne": None},
        },
        {"$set": {
            "needs_reverification": True,
            "updated_at": datetime.utcnow().isoformat(),
        }},
    )