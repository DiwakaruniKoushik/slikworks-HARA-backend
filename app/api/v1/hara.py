from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field

from app.deps import get_db, get_mongo_user_id
from app.utils.webhook_helper import trigger_hara_update_webhook

router = APIRouter()


# =============================================================================
# MODELS
# =============================================================================

class HARACreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    origin: Optional[str] = None  # "requirements" | None

class HARAUpdate(BaseModel):
    name:   Optional[str] = Field(None, min_length=1, max_length=200)
    status: Optional[str] = Field(None, pattern="^(draft|in_progress|in_review|completed)$")

class HARAResponse(BaseModel):
    id:        str
    projectId: str
    name:      str
    status:    str
    version:   int
    createdAt: str
    updatedAt: str

class HARAListItem(BaseModel):
    id:        str
    name:      str
    status:    str
    version:   int
    updatedAt: str


# =============================================================================
# HELPERS
# =============================================================================

async def _get_user_email(mongo_user_id: str, db: AsyncIOMotorDatabase) -> str:
    try:
        user = await db.users.find_one({"_id": ObjectId(mongo_user_id)})
        if user and "email" in user:
            return user["email"]
    except Exception:
        pass
    return mongo_user_id

def _hara_response(doc: dict) -> HARAResponse:
    return HARAResponse(
        id        = str(doc["_id"]),
        projectId = doc["project_id"],
        name      = doc["name"],
        status    = doc.get("status", "draft"),
        version   = doc.get("version", 1),
        createdAt = doc["created_at"],
        updatedAt = doc["updated_at"],
    )


# =============================================================================
# CRUD ENDPOINTS
# =============================================================================

@router.post("/projects/{project_id}/hara", response_model=HARAResponse)
async def create_hara_study(
    project_id:    str,
    data:          HARACreate,
    mongo_user_id: str                  = Depends(get_mongo_user_id),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not await db.projects.find_one({"_id": ObjectId(project_id)}):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")

    now = datetime.utcnow().isoformat()
    doc = {
        "project_id":   project_id,
        "name":         data.name,
        "status":       "draft",
        "version":      1,
        "created_at":   now,
        "updated_at":   now,
        "created_by":   mongo_user_id,
        "origin":       data.origin or "manual",
    }

    result  = await db.hara_studies.insert_one(doc)
    hara_id = str(result.inserted_id)

    user_email = await _get_user_email(mongo_user_id, db)
    await trigger_hara_update_webhook(
        project_id=project_id, user_email=user_email, update_type="general", hara_id=hara_id
    )

    return HARAResponse(
        id=hara_id, projectId=project_id, name=data.name,
        status="draft", version=1, createdAt=now, updatedAt=now,
    )


@router.get("/projects/{project_id}/hara", response_model=List[HARAListItem])
async def list_hara_studies(
    project_id:    str,
    mongo_user_id: str                  = Depends(get_mongo_user_id),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not await db.projects.find_one({"_id": ObjectId(project_id)}):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")

    # cursor = db.hara_studies.find({"project_id": project_id}).sort("updated_at", -1)
    cursor = db.hara_studies.find({
        "project_id": project_id,
        "$or": [
            {"origin": {"$exists": False}},
            {"origin": None},
            {"origin": "manual"},
        ],
    }).sort("updated_at", -1)
    
    return [
        HARAListItem(
            id        = str(doc["_id"]),
            name      = doc["name"],
            status    = doc.get("status", "draft"),
            version   = doc.get("version", 1),
            updatedAt = doc["updated_at"],
        )
        async for doc in cursor
    ]


@router.get("/hara/{hara_id}", response_model=dict)
async def get_hara_study(
    hara_id:       str,
    mongo_user_id: str                  = Depends(get_mongo_user_id),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    hara = await db.hara_studies.find_one({"_id": ObjectId(hara_id)})
    if not hara:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="HARA study not found")

    # arch_cursor = db.hara_architectures.find({"hara_study_id": hara_id}).sort("uploaded_at", -1)
    # diagrams = [
    #     {
    #         "id":          str(a["_id"]),
    #         "projectId":   a["project_id"],
    #         "haraStudyId": a["hara_study_id"],
    #         "filename":    a["filename"],
    #         "fileType":    a["file_type"],
    #         "fileSize":    a["file_size"],
    #         "uploadedBy":  a["uploaded_by"],
    #         "isVisible":   a.get("is_visible", False),
    #         "uploadedAt":  a["uploaded_at"],
    #         "updatedAt":   a.get("updated_at", a["uploaded_at"]),
    #     }
    #     async for a in arch_cursor
    # ]

    # if len(diagrams) > 1:
    #     for old in diagrams[1:]:
    #         await db.hara_architectures.delete_one({"_id": ObjectId(old["id"])})
    #     diagrams = [diagrams[0]]

    # return {
    #     "id":        str(hara["_id"]),
    #     "projectId": hara["project_id"],
    #     "name":      hara["name"],
    #     "architecture": {
    #         "diagrams":         diagrams,
    #         "visibleDiagramId": diagrams[0]["id"] if diagrams else None,
    #     },
    #     "status":    hara.get("status", "draft"),
    #     "version":   hara.get("version", 1),
    #     "createdAt": hara["created_at"],
    #     "updatedAt": hara["updated_at"],
    # }
    
    vehicle_info_doc = await db.hara_vehicle_info.find_one({"hara_study_id": hara_id})
    vehicle_info = None
    if vehicle_info_doc:
        vehicle_info_doc["id"] = str(vehicle_info_doc.pop("_id"))
        assumptions = vehicle_info_doc.get("assumptions") or []
        vehicle_info = {
        "id":               vehicle_info_doc["id"],
        "haraStudyId":      vehicle_info_doc.get("hara_study_id"),
        "vehicleType":      vehicle_info_doc.get("vehicle_type"),
        "automationType":   vehicle_info_doc.get("automation_type"),
        "maxAcceleration":  vehicle_info_doc.get("max_acceleration"),
        "maxDeceleration":  vehicle_info_doc.get("max_deceleration"),
        "maxSpeed":         vehicle_info_doc.get("max_speed"),
        "steeringCapability": {
            "velocityMs":       vehicle_info_doc.get("steering_capability", {}).get("velocity_ms"),
            "steeringAngleDeg": vehicle_info_doc.get("steering_capability", {}).get("steering_angle_deg"),
        } if vehicle_info_doc.get("steering_capability") else None,
        "assumptions": [
            {
                "assumptionId": a.get("assumption_id", ""),
                "description":  a.get("description", ""),
                "createdAt":    a.get("created_at").isoformat() if hasattr(a.get("created_at"), "isoformat") else str(a.get("created_at", "")),
            }
            for a in assumptions
        ],
        "updatedBy":  vehicle_info_doc.get("updated_by"),
        "createdAt":  vehicle_info_doc.get("created_at"),
        "updatedAt":  vehicle_info_doc.get("updated_at"),
        }

    return {
        "id":          str(hara["_id"]),
        "projectId":   hara["project_id"],
        "name":        hara["name"],
        "vehicleInfo": vehicle_info,
        "status":      hara.get("status", "draft"),
        "version":     hara.get("version", 1),
        "createdAt":   hara["created_at"],
        "updatedAt":   hara["updated_at"],
    }


@router.patch("/hara/{hara_id}", response_model=HARAResponse)
async def update_hara_study(
    hara_id:       str,
    data:          HARAUpdate,
    mongo_user_id: str                  = Depends(get_mongo_user_id),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not await db.hara_studies.find_one({"_id": ObjectId(hara_id)}):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="HARA study not found")

    updates = {"updated_at": datetime.utcnow().isoformat()}
    if data.name   is not None: updates["name"]   = data.name
    if data.status is not None: updates["status"] = data.status

    await db.hara_studies.update_one({"_id": ObjectId(hara_id)}, {"$set": updates})
    return _hara_response(await db.hara_studies.find_one({"_id": ObjectId(hara_id)}))


@router.delete("/hara/{hara_id}")
async def delete_hara_study(
    hara_id:       str,
    mongo_user_id: str                  = Depends(get_mongo_user_id),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    hara = await db.hara_studies.find_one({"_id": ObjectId(hara_id)})
    if not hara:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="HARA study not found")

    project_id = hara["project_id"]
    user_email = await _get_user_email(mongo_user_id, db)

    # await db.hara_architectures.delete_many({"hara_study_id": hara_id})
    await db.hara_vehicle_info.delete_many({"hara_study_id": hara_id})
    await db.hara_operating_scenarios.delete_many({"hara_study_id": hara_id})  # ← add
    await db.hara_hazards.delete_many({"hara_study_id": hara_id})              # ← add
    await db.hara_studies.delete_one({"_id": ObjectId(hara_id)})
    await db.hara_mappings.delete_many({"hara_study_id": hara_id})

    await trigger_hara_update_webhook(
        project_id=project_id, user_email=user_email, update_type="general", hara_id=hara_id
    )

    return {"success": True, "message": "HARA study deleted successfully"}


@router.patch("/hara/{hara_id}/rename", response_model=HARAResponse)
async def rename_hara_study(
    hara_id:       str,
    data:          HARACreate,
    mongo_user_id: str                  = Depends(get_mongo_user_id),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not await db.hara_studies.find_one({"_id": ObjectId(hara_id)}):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="HARA study not found")

    await db.hara_studies.update_one(
        {"_id": ObjectId(hara_id)},
        {"$set": {"name": data.name, "updated_at": datetime.utcnow().isoformat()}},
    )
    updated    = await db.hara_studies.find_one({"_id": ObjectId(hara_id)})
    user_email = await _get_user_email(mongo_user_id, db)

    await trigger_hara_update_webhook(
        project_id=updated["project_id"], user_email=user_email,
        update_type="general", hara_id=hara_id,
    )

    return _hara_response(updated)