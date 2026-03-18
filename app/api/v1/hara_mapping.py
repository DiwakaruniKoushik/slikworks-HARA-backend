# app/api/v1/hara_mapping.py

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import List, Literal
from pydantic import BaseModel, Field, ConfigDict
from app.deps import get_db
from app.models.hara_mappings import (
    HaraMappingCreate, 
    HaraMappingResponse, 
    HaraMappingsBulkResponse, 
)
from app.repos.hara_mapping_repo import HaraMappingRepository
from app.utils.webhook_helper import trigger_hara_update_webhook
from app.services.hara_locks import hazard_lock_manager

router = APIRouter()

# =============================================================================
# HELPERS
# =============================================================================

async def _get_user_email(user_id: str, db: AsyncIOMotorDatabase) -> str:
    try: 
        user = await db.users.find_one({"_id": ObjectId(user_id)})
        if user and "email" in user:
            return user["email"]
    except Exception:
        pass
    return user_id  # fallback to user_id if email not found

def _to_response(doc) -> HaraMappingResponse:
    return HaraMappingResponse(
    id=str(doc.id),
    project_id=doc.project_id,
    hara_study_id=doc.hara_study_id,
    hazard_id=doc.hazard_id,
    operating_scenario_ids=doc.operating_scenario_ids,
    updated_by=doc.updated_by,
    created_at=doc.created_at,
    updated_at=doc.updated_at,
    )
    
async def _webhook(project_id: str, user_email: str, hara_study_id: str, metadata: dict):
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=user_email,
        update_type="mapping",
        hara_id=hara_study_id,
        metadata=metadata
    )
    
    
# =============================================================================
# GET ALL MAPPINGS FOR A STUDY
# GET /api/v1/hara/{hara_study_id}/mappings
#
# Returns all mappings for a study. Frontend uses this to initialise
# the mapping tab — one call loads the full state.
# =============================================================================

@router.get(
    "/{hara_study_id}/mappings",
    response_model=HaraMappingsBulkResponse,
    summary="Get all hazard→OS mappings for a HARA study",
)
async def get_mappings(
    hara_study_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    repo     = HaraMappingRepository(db)
    mappings = await repo.get_by_study(hara_study_id)
    return HaraMappingsBulkResponse(
        hara_study_id=hara_study_id,
        mappings=[_to_response(m) for m in mappings],
    )


# =============================================================================
# UPSERT MAPPING FOR A HAZARD
# POST /api/v1/hara/{hara_study_id}/mappings
#
# Creates or replaces the OS list for a given hazard.
# Passing an empty operatingScenarioIds list effectively clears the mapping.
# =============================================================================

@router.post(
    "/{hara_study_id}/mappings",
    response_model=HaraMappingResponse,
    status_code=status.HTTP_200_OK,
)
async def upsert_mapping(
    hara_study_id: str,
    data: HaraMappingCreate,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    if data.hara_study_id != hara_study_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="hara_study_id in URL and body do not match",
        )

    repo = HaraMappingRepository(db)

    # ── Find removed OS IDs before upserting ──────────────────────────────────
    existing = await repo.get_by_hazard(hara_study_id, data.hazard_id)
    old_os_ids = set(existing.operating_scenario_ids) if existing else set()
    new_os_ids = set(data.operating_scenario_ids)
    removed_os_ids = old_os_ids - new_os_ids

    # ── Upsert the mapping ────────────────────────────────────────────────────
    result = await repo.upsert(data)

    # ── Delete assessments for removed OS-hazard pairs ────────────────────────
    if removed_os_ids:
        await db["hara_risk_assessments"].delete_many({
            "hara_study_id": hara_study_id,
            "hazard_id":     data.hazard_id,
            "scenario_id":   {"$in": list(removed_os_ids)},
        })

    user_email = await _get_user_email(data.updated_by, db)
    await _webhook(
        project_id=data.project_id,
        user_email=user_email,
        hara_study_id=hara_study_id,
        metadata={
            "changeType":           "mapping_update",
            "hazardId":             data.hazard_id,
            "operatingScenarioIds": data.operating_scenario_ids,
        },
    )

    return _to_response(result)
# =============================================================================
# DELETE MAPPING FOR A HAZARD
# DELETE /api/v1/hara/{hara_study_id}/mappings/{hazard_id}
#
# Removes all OS links for the given hazard.
# =============================================================================

@router.delete("/{hara_study_id}/mappings/{hazard_id}")
async def delete_mapping(
    hara_study_id: str,
    hazard_id:     str,
    project_id:    str = Query(...),
    updated_by:    str = Query(default="system"),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    repo    = HaraMappingRepository(db)

    # ── Delete all assessments for this hazard before removing mapping ────────
    await db["hara_risk_assessments"].delete_many({
        "hara_study_id": hara_study_id,
        "hazard_id":     hazard_id,
    })

    deleted = await repo.delete_by_hazard(hara_study_id, hazard_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Mapping not found",
        )

    user_email = await _get_user_email(updated_by, db)
    await _webhook(
        project_id=project_id,
        user_email=user_email,
        hara_study_id=hara_study_id,
        metadata={"changeType": "mapping_delete", "hazardId": hazard_id},
    )

    return {"success": True, "message": "Mapping deleted"}    
    
# =============================================================================
# HAZARD LOCK MODELS AND GET POST REQUESTS
# =============================================================================

class HazardLockRequest(BaseModel):
    project_id: str = Field(..., alias="projectId")
    user_id: str = Field(...,alias="userId")
    session_id: str = Field(..., alias="sessionId")
    action: Literal["acquire","release","heartbeat"] = Field(...,alias="action")
    model_config = ConfigDict(populate_by_name = True)
    
# POST REQUEST

@router.post(
    "/{hara_study_id}/hazards/{hazard_id}/lock",
    summary="Acquire, release, or heartbeat a hazard mapping lock",
)
async def hazard_lock(
    hara_study_id: str,
    hazard_id:     str,
    data:          HazardLockRequest
):
    if data.action in ("acquire","heartbeat"):
        success = hazard_lock_manager.acquire(
            hara_id=hara_study_id,
            hazard_id=hazard_id,
            user_id=data.user_id,
            session_id=data.session_id
        )
        if not success:
            existing = hazard_lock_manager.get_lock(hara_study_id,hazard_id)
            return {
                "success": False,
                "lockedBy": existing["userId"] if existing else None
            }
        
        await trigger_hara_update_webhook(
            project_id=data.project_id,
            user_email=data.user_id,
            update_type="hazard_locked",
            hara_id=hara_study_id,
            metadata={
                "hazardId": hazard_id,
                "lockedBy": data.user_id,
                "sessionId": data.session_id
            },
        )
        
        return {"success": True}

    # action == "release"
    released = hazard_lock_manager.release(
        hara_id=hara_study_id,
        hazard_id=hazard_id,
        user_id=data.user_id,
    )
    
    if released:
        await trigger_hara_update_webhook(
            project_id=data.project_id,
            user_email=data.user_id,
            update_type="hazard_unlocked",
            hara_id=hara_study_id,
            metadata={
                "hazardId": hazard_id
            },
        )
        
    return {"success": released}

@router.get("/{hara_study_id}/locks", 
            summary= "Get all active hazard locks for a HARA study")
async def get_study_locks(hara_study_id: str):
    locks = hazard_lock_manager.get_all_locks_for_study(hara_id=hara_study_id)
    return {"locks": locks}