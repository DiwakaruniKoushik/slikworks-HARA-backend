# app/api/v1/hara_mapping.py

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import List, Literal
from pydantic import BaseModel, Field, ConfigDict
import json
import logging
from anthropic import AsyncAnthropic
from app.config import settings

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
logger = logging.getLogger(__name__)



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
# AI MAPPING RECOMMENDATION MODELS
# =============================================================================

class AIMappingRecommendRequest(BaseModel):
    project_id: str = Field(..., alias="projectId")
    hazard_id: str = Field(..., alias="hazardId")
    requested_by: str = Field(..., alias="requestedBy")
    model_config = ConfigDict(populate_by_name=True)
    
class ScenarioRecommendation(BaseModel):
    scenario_id: str 
    recommended: bool
    confidence: Literal["high", "medium", "low"]
    rationale: str
    
class AIMappingRecommendResponse(BaseModel):
    hara_study_id: str
    hazard_id: str
    recommendations: List[ScenarioRecommendation]
    
class AIBulkMappingRecommendRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")
    model_config = ConfigDict(populate_by_name=True)

class HazardRecommendations(BaseModel):
    hazard_id:       str
    recommendations: List[ScenarioRecommendation]

class AIBulkMappingRecommendResponse(BaseModel):
    hara_study_id: str
    hazards:       List[HazardRecommendations]
    
# =============================================================================
# PROMPT FOR MAPPING RECOMMENDATION
# =============================================================================

_BULK_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.
Your task is to determine which operating scenarios are relevant to each hazard in a HARA study.

Return ONLY a valid JSON object — no markdown, no explanation, no preamble:
{
  "<hazard_mongo_id>": [
    {
      "scenario_id": "<exact scenario id string>",
      "recommended": <true|false>,
      "confidence": "<high|medium|low>",
      "rationale": "<one sentence: why this scenario is or is not relevant to the hazard>"
    }
  ]
}

Guidance:
- The top-level keys must be exactly the hazard IDs provided
- recommended=true  → hazard could plausibly occur and create risk in this scenario
- high confidence   → clear physical or causal link between hazard and scenario
- medium confidence → plausible but conditional relationship
- low confidence    → edge case or weak relationship; still recommended if non-trivial risk exists
- Consider vehicle type, automation level, and all vehicle parameters when assessing relevance
- Consider safety assumptions as constraints
- Every scenario must appear exactly once per hazard"""

def _build_bulk_mapping_prompt(
    hazards:        list[dict],
    scenarios:      list[dict],
    vehicle_info:   dict,
    automation_type: str,
    assumptions:    list[dict],
) -> str:
    lines: list[str] = []

    if vehicle_info:
        lines.append("Vehicle Information:")
        vt = vehicle_info.get("vehicle_type")
        ms = vehicle_info.get("max_speed")
        ma = vehicle_info.get("max_acceleration")
        md = vehicle_info.get("max_deceleration")
        sc = vehicle_info.get("steering_capability") or {}
        if vt: lines.append(f"  Vehicle Type: {vt}")
        if ms is not None: lines.append(f"  Max Speed: {ms} km/h")
        if ma is not None: lines.append(f"  Max Acceleration: {ma} m/s²")
        if md is not None: lines.append(f"  Max Deceleration: {md} m/s²")
        if sc.get("steering_angle_deg") is not None:
            lines.append(f"  Max Steering Angle: {sc['steering_angle_deg']}°")
        if sc.get("velocity_ms") is not None:
            lines.append(f"  Steering Reference Velocity: {sc['velocity_ms']} m/s")

    if automation_type:
        lines.append(f"\nAutomation Type: {automation_type}")

    if assumptions:
        lines.append("\nSafety Assumptions:")
        for a in assumptions:
            lines.append(f"  [{a.get('assumption_id', '?')}] {a.get('description', '')}")

    lines.append(f"\nHazards ({len(hazards)} total):")
    for h in hazards:
        lines.append(
            f'  ID: {h["id"]} | HazardID: {h.get("hazard_id", "")} | '
            f'Name: {h.get("name", "")} | '
            f'Description: {h.get("description", "") or "Not provided"}'
        )

    lines.append(f"\nOperating Scenarios ({len(scenarios)} total):")
    for s in scenarios:
        lines.append(
            f'  ID: {s["id"]} | Type: {s.get("type", "—")} | '
            f'Exposure: {s.get("exposure", "—")} | '
            f'Scenario: {s.get("description", "")}'
        )

    lines.append("\nFor each hazard ID, assess which scenarios are relevant.")
    return "\n".join(lines)

_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.
Your task is to determine which operating scenarios are relevant to a given hazard —
i.e., scenarios where the hazard could realistically manifest and create a hazardous event.

Return ONLY a valid JSON array — no markdown, no explanation, no preamble:
[
  {
    "scenario_id": "<exact id string provided>",
    "recommended": <true|false>,
    "confidence": "<high|medium|low>",
    "rationale": "<one sentence: why this scenario is or is not relevant to the hazard>"
  }
]

Guidance:
- recommended=true  → hazard could plausibly occur and create risk in this scenario
- high confidence   → clear physical or causal link between hazard and scenario
- medium confidence → plausible but conditional relationship
- low confidence    → edge case or weak relationship; still recommended if non-trivial risk exists
- Consider vehicle type, automation level, and all vehicle parameters when assessing relevance
- Consider safety assumptions as constraints - an assumption could eliminate an obvious operating scenario for a hazard or include an operating scenario for a hazard
- Every scenario in the input must appear exactly once in your output"""

def _build_mapping_prompt(
    hazard_id: str,
    hazard_name: str,
    hazard_description: str,
    scenarios: list[dict],
    vehicle_info: dict,
    automation_type: str,
    assumptions: list[dict],
) -> str:
    lines: list[str] = [
        f"Hazard: {hazard_id} — {hazard_name}",
        f"Description: {hazard_description or 'Not provided'}",
    ]
    
    if vehicle_info:
        lines.append("\nVehicle Information:")
        vt = vehicle_info.get("vehicle_type")
        ms = vehicle_info.get("max_speed")
        ma = vehicle_info.get("max_acceleration")
        md = vehicle_info.get("max_deceleration")
        sc = vehicle_info.get("steering_capability") or {}

        if vt:
            lines.append(f"  Vehicle Type: {vt}")
        if ms is not None:
            lines.append(f"  Max Speed: {ms} km/h")
        if ma is not None:
            lines.append(f"  Max Acceleration: {ma} m/s²")
        if md is not None:
            lines.append(f"  Max Deceleration: {md} m/s²")
        if sc.get("steering_angle_deg") is not None:
            lines.append(f"  Max Steering Angle: {sc['steering_angle_deg']}°")
        if sc.get("velocity_ms") is not None:
            lines.append(f"  Steering Reference Velocity: {sc['velocity_ms']} m/s")

    if automation_type:
        lines.append(f"\nAutomation Type: {automation_type}")

    if assumptions:
        lines.append("\nSafety Assumptions:")
        for a in assumptions:
            lines.append(f"  [{a.get('assumption_id', '?')}] {a.get('description', '')}")

    lines.append(f"\nOperating Scenarios ({len(scenarios)} total):")
    for s in scenarios:
        lines.append(
            f'  ID: {s["id"]} | Type: {s.get("type", "—")} | '
            f'Exposure: {s.get("exposure", "—")} | '
            f'Scenario: {s.get("description", "")}'
        )

    lines.append("\nAssess which scenarios are relevant to this hazard.")
    return "\n".join(lines)




@router.post(
    "/{hara_study_id}/mappings/ai-recommend",
    response_model=AIMappingRecommendResponse,
    summary="AI-recommend OS mapping for a hazard",
)
async def ai_recommend_mapping(
    hara_study_id: str,
    data: AIMappingRecommendRequest,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ANTHROPIC_API_KEY is not configured." 
        )
        
    #--------Load Hazards-------------------------------------
    from bson import ObjectId as _ObjId
    hazard_doc = None
    try:
        hazard_doc = await db["hara_hazards"].find_one({"_id": _ObjId(data.hazard_id)})
    except Exception:
        pass
    if not hazard_doc:
        hazard_doc = await db["hara_hazard"].find_one({
            "hara_study_id": hara_study_id,
            "hazard_id": data.hazard_id,
        })
        
    if not hazard_doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard not found")

    #--------Load all Operating Scenarios---------------------
    scenario_docs = await db["hara_operating_scenarios"].find({
        "hara_study_id": hara_study_id    
        }).to_list(length=None)
    
    if not scenario_docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No operating scenarios found for this study",
        )
        
    scenarios = [
        {
            "id": str(s["_id"]),
            "type": s.get("type", ""),
            "description": s.get("description","") or s.get("scenario",""),
            "exposure": s.get("exposure",""),
        }
        for s in scenario_docs
    ]
    
    
    #-------Load vehicle information + assumptions-------------

    vehicle_info_doc = await db["hara_vehicle_info"].find_one({"hara_study_id": hara_study_id})
    vehicle_info     = vehicle_info_doc or {}
    automation_type  = vehicle_info.get("automation_type", "")

    assumption_docs = await db["hara_assumptions"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    assumptions = [
        {
            "assumption_id": a.get("assumption_id", str(a["_id"])),
            "description":   a.get("description", ""),
        }
        for a in assumption_docs
    ]
    
    
    #---------Call Claude---------------------------------------
    
    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    prompt = _build_mapping_prompt(
        hazard_id = hazard_doc.get("hazard_id") or str(hazard_doc["_id"]),
        hazard_name = hazard_doc.get("name",""),
        hazard_description = hazard_doc.get("description", ""),
        scenarios=scenarios,
        vehicle_info=vehicle_info,
        automation_type=automation_type,
        assumptions=assumptions
    )
    
    try:
        message = await client.messages.create(
            model      = "claude-sonnet-4-20250514",
            max_tokens = 2048,
            temperature = 0,
            system     = _MAPPING_SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": prompt}],
        )
    except Exception as exc:
        logger.error(f"Anthropic call failed for ai-recommend mapping: {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI service error: {str(exc)}",
        )
        
    raw = message.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        ai_data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error(f"Failed to parse AI mapping response: {raw[:300]}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI returned malformed JSON",
        )
        
    valid_ids = {s["id"] for s in scenarios}
    recommendations = []
    for item in ai_data:
        sid = item.get("scenario_id", "")
        if sid not in valid_ids:
            continue
        recommendations.append(ScenarioRecommendation(
            scenario_id = sid,
            recommended = bool(item.get("recommended") or item.get("recommend", False)),
            confidence  = item.get("confidence", "low"),
            rationale   = item.get("rationale", ""),
        ))

    return AIMappingRecommendResponse(
        hara_study_id   = hara_study_id,
        hazard_id       = data.hazard_id,
        recommendations = recommendations,
    )
    
import asyncio

@router.post(
    "/{hara_study_id}/mappings/ai-recommend-all",
    response_model=AIBulkMappingRecommendResponse,
    summary="AI-recommended OS mappings for all hazards in one call",
)
async def ai_recommend_all_mappings(
    hara_study_id: str,
    data:          AIBulkMappingRecommendRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ANTHROPIC_API_KEY is not configured",
        )

    # ── 1. Load all hazards ───────────────────────────────────────────────────
    hazard_docs = await db["hara_hazards"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    if not hazard_docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No hazards found for this study",
        )

    # ── 2. Load all operating scenarios ───────────────────────────────────────
    scenario_docs = await db["hara_operating_scenarios"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    if not scenario_docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No operating scenarios found for this study",
        )

    hazards = [
        {
            "id":          str(h["_id"]),
            "hazard_id":   h.get("hazard_id", ""),
            "name":        h.get("name", ""),
            "description": h.get("description", ""),
        }
        for h in hazard_docs
    ]
    scenarios = [
        {
            "id":          str(s["_id"]),
            "type":        s.get("type", ""),
            "description": s.get("description", "") or s.get("scenario", ""),
            "exposure":    s.get("exposure", ""),
        }
        for s in scenario_docs
    ]

    # ── 3. Load vehicle info + assumptions ────────────────────────────────────
    vehicle_info_doc = await db["hara_vehicle_info"].find_one({"hara_study_id": hara_study_id})
    vehicle_info     = vehicle_info_doc or {}
    automation_type  = vehicle_info.get("automation_type", "")

    assumption_docs = await db["hara_assumptions"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    assumptions = [
        {
            "assumption_id": a.get("assumption_id", str(a["_id"])),
            "description":   a.get("description", ""),
        }
        for a in assumption_docs
    ]

    # ── 4. One Claude call per hazard, all parallel ───────────────────────────
    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    valid_scenario_ids = {s["id"] for s in scenarios}

    async def _recommend_one(hazard: dict) -> HazardRecommendations:
        prompt = _build_mapping_prompt(
            hazard_id          = hazard["hazard_id"],
            hazard_name        = hazard["name"],
            hazard_description = hazard["description"],
            scenarios          = scenarios,
            vehicle_info       = vehicle_info,
            automation_type    = automation_type,
            assumptions        = assumptions,
        )
        try:
            message = await client.messages.create(
                model       = "claude-sonnet-4-20250514",
                max_tokens  = 2048,
                temperature = 0,
                system      = _MAPPING_SYSTEM_PROMPT,
                messages    = [{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            logger.error(f"Anthropic call failed for hazard {hazard['id']}: {exc}")
            return HazardRecommendations(hazard_id=hazard["id"], recommendations=[])

        raw = message.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            ai_data = json.loads(raw)
        except json.JSONDecodeError:
            logger.error(f"Malformed JSON for hazard {hazard['id']}: {raw[:200]}")
            return HazardRecommendations(hazard_id=hazard["id"], recommendations=[])

        recs = []
        for item in ai_data:
            sid = item.get("scenario_id", "")
            if sid not in valid_scenario_ids:
                continue
            recs.append(ScenarioRecommendation(
                scenario_id = sid,
                recommended = bool(item.get("recommended") or item.get("recommend", False)),
                confidence  = item.get("confidence", "low"),
                rationale   = item.get("rationale", ""),
            ))
        return HazardRecommendations(hazard_id=hazard["id"], recommendations=recs)

    results = await asyncio.gather(*[_recommend_one(h) for h in hazards])

    return AIBulkMappingRecommendResponse(
        hara_study_id = hara_study_id,
        hazards       = list(results),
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
# HAZARD LOCK MODELS 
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

