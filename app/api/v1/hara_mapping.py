# app/api/v1/hara_mapping.py

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import List, Literal, Optional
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
    return user_id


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
        metadata=metadata,
    )


def _extract_json_object(raw: str) -> dict:
    """
    Robustly extract a JSON object from an AI response.
    Finds the first { and last } — handles fences, preamble, truncation.
    """
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            inner = parts[1]
            if inner.startswith("json"):
                inner = inner[4:]
            text = inner.strip()
    start = text.find("{")
    end   = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {text[:200]}")
    return json.loads(text[start: end + 1])


def _extract_json_array(raw: str) -> list:
    """
    Robustly extract a JSON array from an AI response.
    Finds the first [ and last ] — handles fences, preamble, truncation.
    """
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            inner = parts[1]
            if inner.startswith("json"):
                inner = inner[4:]
            text = inner.strip()
    start = text.find("[")
    end   = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON array found in response: {text[:200]}")
    return json.loads(text[start: end + 1])


# =============================================================================
# GET ALL MAPPINGS FOR A STUDY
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
    project_id:   str = Field(..., alias="projectId")
    hazard_id:    str = Field(..., alias="hazardId")
    requested_by: str = Field(..., alias="requestedBy")
    model_config = ConfigDict(populate_by_name=True)


class ScenarioRecommendation(BaseModel):
    scenario_id: str
    recommended: bool
    confidence:  Literal["high", "medium", "low"]
    rationale:   str


class AIMappingRecommendResponse(BaseModel):
    hara_study_id:   str
    hazard_id:       str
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
# PROMPTS
# =============================================================================

# ── Single-hazard prompt (used by /ai-recommend only) ────────────────────────

_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.
Your task is to determine which operating scenarios are relevant to a given hazard.

Return ONLY a valid JSON array — no markdown, no explanation, no preamble:
[
  {
    "scenario_id": "<exact id string provided>",
    "recommended": <true|false>,
    "confidence": "<high|medium|low>",
    "rationale": "<one sentence: why this scenario is or is not relevant>"
  }
]

Guidance:
- recommended=true  → hazard could plausibly manifest and create risk in this scenario
- high confidence   → clear physical or causal link
- medium confidence → plausible but conditional relationship
- low confidence    → edge case; still recommended if non-trivial risk exists
- Every scenario in the input must appear exactly once in your output"""


def _build_mapping_prompt(
    hazard_id:          str,
    hazard_name:        str,
    hazard_description: str,
    scenarios:          list[dict],
    vehicle_info:       dict,
    automation_type:    str,
    assumptions:        list[dict],
) -> str:
    lines = [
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
    lines.append(f"\nOperating Scenarios ({len(scenarios)} total):")
    for s in scenarios:
        lines.append(
            f'  ID: {s["id"]} | Type: {s.get("type", "—")} | '
            f'Exposure: {s.get("exposure", "—")} | '
            f'Scenario: {s.get("description", "")}'
        )
    lines.append("\nAssess which scenarios are relevant to this hazard.")
    return "\n".join(lines)


# ── Diff prompt (used by /ai-recommend-all — Option B) ───────────────────────

_DIFF_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.

You are given a hazard and a list of operating scenarios. Some scenarios are ALREADY MAPPED
to this hazard (shown below). Your task is to recommend only the changes:
- Scenarios to ADD (not yet mapped, but should be)
- Scenarios to REMOVE (currently mapped, but should not be)

Do NOT mention scenarios you want to keep — they are implicitly preserved.

Return ONLY a valid JSON object — no markdown, no explanation, no preamble:
{
  "add": [
    {
      "scenario_id": "<exact id string>",
      "confidence": "<high|medium|low>",
      "rationale": "<one sentence: why this scenario is relevant to the hazard>"
    }
  ],
  "remove": [
    {
      "scenario_id": "<exact id string>",
      "rationale": "<one sentence: why this scenario should be removed>"
    }
  ]
}

Rules:
- Only include scenario IDs from the provided list
- "add" contains scenarios not currently mapped that the hazard should cover
- "remove" contains currently-mapped scenarios where the link is incorrect or unnecessary
- If no additions are needed, "add" must be an empty array []
- If no removals are needed, "remove" must be an empty array []
- high confidence   → clear physical or causal link
- medium confidence → plausible but conditional relationship
- low confidence    → edge case or weak link worth flagging
- Consider vehicle type, automation level, speed parameters and safety assumptions"""


def _build_diff_mapping_prompt(
    hazard_id:            str,
    hazard_name:          str,
    hazard_description:   str,
    scenarios:            list[dict],
    currently_mapped_ids: set[str],
    vehicle_info:         dict,
    automation_type:      str,
    assumptions:          list[dict],
) -> str:
    lines = [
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
        lines.append("\nSafety Assumptions (treat as hard constraints):")
        for a in assumptions:
            lines.append(f"  [{a.get('assumption_id', '?')}] {a.get('description', '')}")

    # Show currently mapped scenarios explicitly
    mapped_scenarios   = [s for s in scenarios if s["id"] in currently_mapped_ids]
    unmapped_scenarios = [s for s in scenarios if s["id"] not in currently_mapped_ids]

    if mapped_scenarios:
        lines.append(f"\nCurrently Mapped Scenarios ({len(mapped_scenarios)} — already linked to this hazard):")
        for s in mapped_scenarios:
            lines.append(
                f'  [MAPPED] ID: {s["id"]} | Type: {s.get("type", "—")} | '
                f'Exposure: {s.get("exposure", "—")} | '
                f'Scenario: {s.get("description", "")}'
            )
    else:
        lines.append("\nCurrently Mapped Scenarios: None — this hazard has no existing mapping.")

    if unmapped_scenarios:
        lines.append(f"\nUnmapped Scenarios ({len(unmapped_scenarios)} — not yet linked):")
        for s in unmapped_scenarios:
            lines.append(
                f'  ID: {s["id"]} | Type: {s.get("type", "—")} | '
                f'Exposure: {s.get("exposure", "—")} | '
                f'Scenario: {s.get("description", "")}'
            )

    lines.append(
        "\nReturn only the scenarios to ADD or REMOVE. "
        "Keep everything else unchanged. If no changes are needed, return empty arrays."
    )
    return "\n".join(lines)


# =============================================================================
# SINGLE HAZARD RECOMMENDATION ENDPOINT
# =============================================================================

@router.post(
    "/{hara_study_id}/mappings/ai-recommend",
    response_model=AIMappingRecommendResponse,
    summary="AI-recommend OS mapping for a single hazard",
)
async def ai_recommend_mapping(
    hara_study_id: str,
    data: AIMappingRecommendRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    if not settings.ANTHROPIC_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ANTHROPIC_API_KEY is not configured.",
        )

    hazard_doc = None
    try:
        hazard_doc = await db["hara_hazards"].find_one({"_id": ObjectId(data.hazard_id)})
    except Exception:
        pass
    if not hazard_doc:
        hazard_doc = await db["hara_hazards"].find_one({
            "hara_study_id": hara_study_id, "hazard_id": data.hazard_id,
        })
    if not hazard_doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard not found")

    scenario_docs = await db["hara_operating_scenarios"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    if not scenario_docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No operating scenarios found for this study",
        )

    scenarios = [
        {
            "id":          str(s["_id"]),
            "type":        s.get("type", ""),
            "description": s.get("description", "") or s.get("scenario", ""),
            "exposure":    s.get("exposure", ""),
        }
        for s in scenario_docs
    ]

    vehicle_info_doc = await db["hara_vehicle_info"].find_one({"hara_study_id": hara_study_id})
    vehicle_info     = vehicle_info_doc or {}
    automation_type  = vehicle_info.get("automation_type", "")

    assumption_docs = await db["hara_assumptions"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    assumptions = [
        {"assumption_id": a.get("assumption_id", str(a["_id"])), "description": a.get("description", "")}
        for a in assumption_docs
    ]

    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    prompt = _build_mapping_prompt(
        hazard_id          = hazard_doc.get("hazard_id") or str(hazard_doc["_id"]),
        hazard_name        = hazard_doc.get("name", ""),
        hazard_description = hazard_doc.get("description", ""),
        scenarios          = scenarios,
        vehicle_info       = vehicle_info,
        automation_type    = automation_type,
        assumptions        = assumptions,
    )

    try:
        message = await client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=4096, temperature=0,
            system=_MAPPING_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:
        logger.error(f"Anthropic call failed: {exc}")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"AI service error: {exc}")

    try:
        ai_data = _extract_json_array(message.content[0].text)
    except (ValueError, json.JSONDecodeError) as exc:
        logger.error(f"Failed to parse AI mapping response: {exc}")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="AI returned malformed JSON")

    valid_ids = {s["id"] for s in scenarios}
    recommendations = [
        ScenarioRecommendation(
            scenario_id = item.get("scenario_id", ""),
            recommended = bool(item.get("recommended") or item.get("recommend", False)),
            confidence  = item.get("confidence", "low"),
            rationale   = item.get("rationale", ""),
        )
        for item in ai_data
        if item.get("scenario_id", "") in valid_ids
    ]

    return AIMappingRecommendResponse(
        hara_study_id=hara_study_id, hazard_id=data.hazard_id, recommendations=recommendations,
    )


# =============================================================================
# BULK RECOMMENDATION ENDPOINT — Option B diff pipeline
#
# Pipeline:
# 1. Load all hazards, scenarios, vehicle info, assumptions, existing mappings
#    in one DB call each.
# 2. For each hazard, run ONE Claude call SEQUENTIALLY (no parallel — eliminates
#    rate limit collisions entirely).
# 3. Claude receives the hazard, all scenarios (mapped/unmapped flagged), and
#    returns ONLY a diff: {add: [...], remove: [...]}
# 4. Response is tiny (~10–20 items vs 100) — fits in max_tokens=4096 easily.
# 5. Convert diff to the existing recommendations list format (recommended: true
#    for adds, recommended: false for removes) so the frontend AIReviewModal
#    requires zero changes.
# =============================================================================

@router.post(
    "/{hara_study_id}/mappings/ai-recommend-all",
    response_model=AIBulkMappingRecommendResponse,
    summary="AI-recommend OS mapping changes for all hazards (diff-aware)",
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
            # Use scenario field first (matches Excel import), fall back to description
            "description": s.get("scenario", "") or s.get("description", ""),
            "exposure":    s.get("exposure", ""),
        }
        for s in scenario_docs
    ]

    valid_scenario_ids = {s["id"] for s in scenarios}

    # ── 3. Load vehicle info + assumptions ────────────────────────────────────
    vehicle_info_doc = await db["hara_vehicle_info"].find_one({"hara_study_id": hara_study_id})
    vehicle_info     = vehicle_info_doc or {}
    automation_type  = vehicle_info.get("automation_type", "")

    # Assumptions are embedded in vehicle_info document
    raw_assumptions = vehicle_info.get("assumptions") or []
    assumptions = [
        {
            "assumption_id": a.get("assumption_id", str(a.get("_id", "?"))),
            "description":   a.get("description", ""),
        }
        for a in raw_assumptions
        if isinstance(a, dict) and a.get("description", "").strip()
    ]

    # ── 4. Load all existing mappings upfront — one DB call ───────────────────
    # keyed by mongo hazard _id (string) → set of OS IDs
    mapping_docs = await db["hara_mappings"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    existing_map: dict[str, set[str]] = {}
    for m in mapping_docs:
        hid = m.get("hazard_id", "")
        existing_map[hid] = set(m.get("operating_scenario_ids", []))

    # ── 5. Sequential Claude calls — one per hazard ───────────────────────────
    # Sequential = zero chance of rate limit collision.
    # With 10 hazards: 10 × ~3s = ~30s. Acceptable.
    client  = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    results: list[HazardRecommendations] = []

    for hazard in hazards:
        hid              = hazard["id"]
        currently_mapped = existing_map.get(hid, set())

        prompt = _build_diff_mapping_prompt(
            hazard_id            = hazard["hazard_id"],
            hazard_name          = hazard["name"],
            hazard_description   = hazard["description"],
            scenarios            = scenarios,
            currently_mapped_ids = currently_mapped,
            vehicle_info         = vehicle_info,
            automation_type      = automation_type,
            assumptions          = assumptions,
        )

        try:
            message = await client.messages.create(
                model       = "claude-sonnet-4-20250514",
                max_tokens  = 4096,
                temperature = 0,
                system      = _DIFF_MAPPING_SYSTEM_PROMPT,
                messages    = [{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            logger.error(f"Anthropic call failed for hazard {hid}: {exc}")
            # Graceful degradation — return empty diff for this hazard
            results.append(HazardRecommendations(hazard_id=hid, recommendations=[]))
            continue

        raw = message.content[0].text

        try:
            diff = _extract_json_object(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.error(f"Malformed JSON for hazard {hid}: {exc}\nRaw: {raw[:300]}")
            results.append(HazardRecommendations(hazard_id=hid, recommendations=[]))
            continue

        # ── Convert diff → recommendations list ───────────────────────────────
        # This preserves the existing frontend contract:
        #   recommended=true  → add (scenario not currently mapped, Claude suggests linking)
        #   recommended=false → remove (currently mapped, Claude suggests unlinking)
        # The frontend AIReviewModal already handles both cases correctly.
        recs: list[ScenarioRecommendation] = []

        for item in diff.get("add", []):
            sid = item.get("scenario_id", "")
            if sid not in valid_scenario_ids:
                continue
            if sid in currently_mapped:
                # Already mapped — skip (Claude hallucinated an add for an existing link)
                continue
            recs.append(ScenarioRecommendation(
                scenario_id = sid,
                recommended = True,
                confidence  = item.get("confidence", "medium"),
                rationale   = item.get("rationale", ""),
            ))

        for item in diff.get("remove", []):
            sid = item.get("scenario_id", "")
            if sid not in valid_scenario_ids:
                continue
            if sid not in currently_mapped:
                # Not mapped — skip (nothing to remove)
                continue
            recs.append(ScenarioRecommendation(
                scenario_id = sid,
                recommended = False,
                confidence  = item.get("confidence", "medium"),
                rationale   = item.get("rationale", ""),
            ))

        results.append(HazardRecommendations(hazard_id=hid, recommendations=recs))
        logger.info(
            f"✅ Hazard {hazard['hazard_id']}: "
            f"+{sum(1 for r in recs if r.recommended)} add, "
            f"-{sum(1 for r in recs if not r.recommended)} remove"
        )

    return AIBulkMappingRecommendResponse(
        hara_study_id=hara_study_id,
        hazards=results,
    )


# =============================================================================
# UPSERT MAPPING FOR A HAZARD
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

    existing   = await repo.get_by_hazard(hara_study_id, data.hazard_id)
    old_os_ids = set(existing.operating_scenario_ids) if existing else set()
    new_os_ids = set(data.operating_scenario_ids)
    removed_os_ids = old_os_ids - new_os_ids

    result = await repo.upsert(data)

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
# =============================================================================

@router.delete("/{hara_study_id}/mappings/{hazard_id}")
async def delete_mapping(
    hara_study_id: str,
    hazard_id:     str,
    project_id:    str = Query(...),
    updated_by:    str = Query(default="system"),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    repo = HaraMappingRepository(db)

    await db["hara_risk_assessments"].delete_many({
        "hara_study_id": hara_study_id,
        "hazard_id":     hazard_id,
    })

    deleted = await repo.delete_by_hazard(hara_study_id, hazard_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Mapping not found")

    user_email = await _get_user_email(updated_by, db)
    await _webhook(
        project_id=project_id,
        user_email=user_email,
        hara_study_id=hara_study_id,
        metadata={"changeType": "mapping_delete", "hazardId": hazard_id},
    )

    return {"success": True, "message": "Mapping deleted"}


# =============================================================================
# HAZARD LOCK ENDPOINTS
# =============================================================================

class HazardLockRequest(BaseModel):
    project_id: str       = Field(..., alias="projectId")
    user_id:    str       = Field(..., alias="userId")
    session_id: str       = Field(..., alias="sessionId")
    action:     Literal["acquire", "release", "heartbeat"] = Field(..., alias="action")
    model_config = ConfigDict(populate_by_name=True)


@router.post(
    "/{hara_study_id}/hazards/{hazard_id}/lock",
    summary="Acquire, release, or heartbeat a hazard mapping lock",
)
async def hazard_lock(
    hara_study_id: str,
    hazard_id:     str,
    data:          HazardLockRequest,
):
    if data.action in ("acquire", "heartbeat"):
        success = hazard_lock_manager.acquire(
            hara_id=hara_study_id, hazard_id=hazard_id,
            user_id=data.user_id, session_id=data.session_id,
        )
        if not success:
            existing = hazard_lock_manager.get_lock(hara_study_id, hazard_id)
            return {"success": False, "lockedBy": existing["userId"] if existing else None}
        await trigger_hara_update_webhook(
            project_id=data.project_id, user_email=data.user_id,
            update_type="hazard_locked", hara_id=hara_study_id,
            metadata={"hazardId": hazard_id, "lockedBy": data.user_id, "sessionId": data.session_id},
        )
        return {"success": True}

    released = hazard_lock_manager.release(
        hara_id=hara_study_id, hazard_id=hazard_id, user_id=data.user_id,
    )
    if released:
        await trigger_hara_update_webhook(
            project_id=data.project_id, user_email=data.user_id,
            update_type="hazard_unlocked", hara_id=hara_study_id,
            metadata={"hazardId": hazard_id},
        )
    return {"success": released}


@router.get("/{hara_study_id}/locks", summary="Get all active hazard locks for a HARA study")
async def get_study_locks(hara_study_id: str):
    locks = hazard_lock_manager.get_all_locks_for_study(hara_id=hara_study_id)
    return {"locks": locks}