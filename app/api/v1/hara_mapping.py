# app/api/v1/hara_mapping.py

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from collections import defaultdict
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
from app.utils.hara_invalidate import invalidate_verification

router = APIRouter()
logger = logging.getLogger(__name__)

_CONFIDENCE_MAP = {"h": "high", "m": "medium", "l": "low"}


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
        rationale_map=doc.rationale_map if hasattr(doc, "rationale_map") else {},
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


async def _get_study_type(hara_study_id: str, db: AsyncIOMotorDatabase) -> str:
    """
    Fetch the study_type from hara_studies.
    Defaults to 'iso26262' for backward compatibility with existing documents.
    """
    try:
        doc = await db["hara_studies"].find_one({"_id": ObjectId(hara_study_id)})
        if doc:
            return doc.get("study_type", "iso26262")
    except Exception:
        pass
    return "iso26262"


def _group_functions(function_guideword_links: list) -> dict[str, list[str]]:
    """
    Group guidewords by unique function name from function_guideword_links.
    Handles both snake_case (MongoDB) and camelCase (API response) field names.
    Returns {function_name: [guideword1, guideword2, ...]}
    """
    func_gws: dict[str, list[str]] = defaultdict(list)
    for fgl in (function_guideword_links or []):
        fn = fgl.get("function_name") or fgl.get("functionName", "")
        gw = fgl.get("guideword_name") or fgl.get("guidewordName", "")
        if fn and gw and gw not in func_gws[fn]:
            func_gws[fn].append(gw)
    return dict(func_gws)


def _format_function_block(func_gws: dict[str, list[str]]) -> str:
    """
    Format the function×guideword block for prompt injection.
    """
    if not func_gws:
        return ""
    lines = [
        f"\nFunctions and insufficiency modes from HAZOP ({len(func_gws)} unique function(s)):",
        "For each function, reason independently whether its insufficiency could be"
        " triggered by conditions in the scenario and lead to the hazard.",
    ]
    for fn, gws in func_gws.items():
        lines.append(f"  Function: {fn}")
        for gw in gws:
            lines.append(f"    • Insufficiency mode (guideword): {gw}")
    return "\n".join(lines)


def _format_vehicle_block(vehicle_info: dict, automation_type: str) -> str:
    lines = []
    if vehicle_info:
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
    result = "\nVehicle Information:\n" + "\n".join(lines) if lines else ""
    if automation_type:
        result += f"\nAutomation Type: {automation_type}"
    return result


def _format_assumptions_block(assumptions: list) -> str:
    if not assumptions:
        return ""
    lines = ["\nSafety Assumptions (treat as hard constraints):"]
    for a in assumptions:
        lines.append(f"  [{a.get('assumption_id', '?')}] {a.get('description', '')}")
    return "\n".join(lines)


# =============================================================================
# GET ALL MAPPINGS FOR A STUDY
# =============================================================================

@router.get(
    "/{hara_study_id}/mappings",
    response_model=HaraMappingsBulkResponse,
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
# ISO 26262 MAPPING PROMPTS
# =============================================================================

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
    lines.append(_format_vehicle_block(vehicle_info, automation_type))
    lines.append(_format_assumptions_block(assumptions))
    lines.append(f"\nOperating Scenarios ({len(scenarios)} total):")
    for s in scenarios:
        lines.append(
            f'  ID: {s["id"]} | Type: {s.get("type", "—")} | '
            f'Exposure: {s.get("exposure", "—")} | '
            f'Scenario: {s.get("description", "")}'
        )
    lines.append("\nAssess which scenarios are relevant to this hazard.")
    return "\n".join(lines)


_DIFF_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.

You are given a hazard and a list of operating scenarios. Some scenarios are ALREADY MAPPED
to this hazard. Your task is to recommend only the changes:
- Scenarios to ADD (not yet mapped, but should be)
- Scenarios to REMOVE (currently mapped, but should not be)

Return ONLY a valid JSON object — no markdown, no explanation, no preamble:
{
  "add": [
    {"i": "<exact scenario id>", "c": "<h|m|l>"}
  ],
  "remove": ["<exact scenario id>", "<exact scenario id>"]
}

Where:
  "i" = scenario_id (exact string from input)
  "c" = confidence: h=high, m=medium, l=low

Rules:
- Only include scenario IDs from the provided list
- "add": unmapped scenarios the hazard should cover
- "remove": currently mapped scenarios that should be unlinked
- If no additions needed: "add" must be []
- If no removals needed: "remove" must be []

COMPLETENESS RULES:
- Include every unmapped scenario where the hazard could plausibly manifest, even at low confidence.
- When in doubt, include with c="l". Over-recommending is always safer in safety-critical context.
- Only omit scenarios where the hazard physically CANNOT occur."""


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
    lines.append(_format_vehicle_block(vehicle_info, automation_type))
    lines.append(_format_assumptions_block(assumptions))

    mapped_scenarios   = [s for s in scenarios if s["id"] in currently_mapped_ids]
    unmapped_scenarios = [s for s in scenarios if s["id"] not in currently_mapped_ids]

    if mapped_scenarios:
        lines.append(f"\nCurrently Mapped ({len(mapped_scenarios)}):")
        for s in mapped_scenarios:
            lines.append(
                f'  [MAPPED] {s["id"]} | {s.get("type", "—")} | '
                f'{s.get("exposure", "—")} | {s.get("description", "")}'
            )
    else:
        lines.append("\nCurrently Mapped: None")

    if unmapped_scenarios:
        lines.append(f"\nUnmapped ({len(unmapped_scenarios)}):")
        for s in unmapped_scenarios:
            lines.append(
                f'  {s["id"]} | {s.get("type", "—")} | '
                f'{s.get("exposure", "—")} | {s.get("description", "")}'
            )

    lines.append(
        "\nReturn only the scenarios to ADD or REMOVE. "
        "Keep everything else unchanged. Empty arrays if no changes needed."
    )
    return "\n".join(lines)


# =============================================================================
# SOTIF (ISO 21448) MAPPING PROMPTS
# =============================================================================

_SOTIF_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 21448 (SOTIF) functional safety engineer.

Your task is to determine which operating scenarios are relevant to a given hazard in the
context of SOTIF — that is, whether conditions in the scenario could trigger a functional
insufficiency of the hazard's associated functions, leading to the hazard.

The question is NOT: "Can a hardware/software fault cause the hazard?"
The question IS: "If this function operates CORRECTLY BUT INSUFFICIENTLY in this scenario
(as characterised by the HAZOP guidewords), can the conditions in this scenario trigger
that insufficiency and lead to the hazard?"

For EACH function listed, reason independently:
1. What triggering conditions in this scenario could cause the function's insufficiency?
2. Could that insufficiency, triggered here, lead to the hazard?

If yes for ANY function → recommended=true.

Return ONLY a valid JSON array — no markdown, no explanation, no preamble:
[
  {
    "scenario_id": "<exact id string provided>",
    "recommended": <true|false>,
    "confidence": "<high|medium|low>",
    "rationale": "<3 sentences per relevant function: (1) [GUIDEWORD] [action] of the [Function] function — what that physically means as an insufficiency. (2) This scenario involves [conditions] that create the triggering context for that insufficiency. (3) The resulting hazardous outcome. Example: 'LATE activation of the AEB function means braking response is delayed beyond the critical response window. Freeway exit scenarios involve sudden deceleration and merging conflicts that demand rapid braking. A delayed response here can result in a rear-end collision with slower or stopped traffic during the exit maneuver.'>"
  }
]

Guidance:
- high confidence   → clear triggering condition present in the scenario for at least one function
- medium confidence → plausible triggering condition under certain sub-conditions
- low confidence    → edge case; still recommended if non-trivial risk exists
- Every scenario must appear exactly once in your output
- When in doubt, include with low confidence — over-recommending is safer in safety-critical context
- Only exclude scenarios where the functional insufficiency CANNOT physically be triggered"""


def _build_sotif_mapping_prompt(
    hazard_id:                str,
    hazard_name:              str,
    hazard_description:       str,
    function_guideword_links: list,
    scenarios:                list[dict],
    vehicle_info:             dict,
    automation_type:          str,
    assumptions:              list[dict],
) -> str:
    func_gws = _group_functions(function_guideword_links)

    lines = [
        f"Hazard: {hazard_id} — {hazard_name}",
        f"Description: {hazard_description or 'Not provided'}",
    ]
    lines.append(_format_function_block(func_gws))
    lines.append(_format_vehicle_block(vehicle_info, automation_type))
    lines.append(_format_assumptions_block(assumptions))
    lines.append(f"\nOperating Scenarios ({len(scenarios)} total):")
    for s in scenarios:
        lines.append(
            f'  ID: {s["id"]} | Type: {s.get("type", "—")} | '
            f'Exposure: {s.get("exposure", "—")} | '
            f'Scenario: {s.get("description", "")}'
        )
    lines.append(
        "\nFor each scenario, reason per function whether its insufficiency "
"could be triggered by conditions here and lead to the hazard. "
"Structure each rationale as 3 sentences: (1) GUIDEWORD + function + what the insufficiency physically means. "
"(2) What conditions in this scenario trigger that insufficiency. "
"(3) The resulting hazardous outcome."
    )
    return "\n".join(lines)


_SOTIF_DIFF_MAPPING_SYSTEM_PROMPT = """You are an expert ISO 21448 (SOTIF) functional safety engineer.

You are given a hazard (with its associated functions and insufficiency modes from HAZOP)
and a list of operating scenarios. Some scenarios are ALREADY MAPPED to this hazard.
Your task is to recommend only the changes:
- Scenarios to ADD (not yet mapped, but functional insufficiency could be triggered here)
- Scenarios to REMOVE (currently mapped, but no functional insufficiency can be triggered)

The question for each scenario:
"Could conditions in this scenario trigger ANY of the listed function insufficiency modes,
leading to the hazard?"
If yes → should be mapped. If no insufficiency can be triggered → should not be mapped.

Return ONLY a valid JSON object — no markdown, no explanation, no preamble:
{
  "add": [
    {"i": "<exact scenario id>", "c": "<h|m|l>", "r": "<two to three sentences: which function, what insufficiency mode, what triggering conditions in this scenario make it relevant, and what hazardous outcome could result>"}
  ],
  "remove": ["<exact scenario id>"]
}

Where:
  "i" = scenario_id
  "c" = confidence: h=high, m=medium, l=low
  "r" = rationale: one concise sentence naming the function, its insufficiency, and the triggering condition

Rules:
- Only include scenario IDs from the provided list
- "add": unmapped scenarios where functional insufficiency COULD be triggered
- "remove": mapped scenarios where NO listed functional insufficiency can be triggered
- If no additions needed: "add" must be []
- If no removals needed: "remove" must be []

COMPLETENESS RULES (safety-critical — non-negotiable):
- Reason per function. If any ONE function's insufficiency can be triggered → include.
- When in doubt include with c="l". Over-recommending is always safer than under-recommending.
- Only exclude scenarios where the insufficiency physically CANNOT be triggered under any conditions."""


def _build_sotif_diff_mapping_prompt(
    hazard_id:                str,
    hazard_name:              str,
    hazard_description:       str,
    function_guideword_links: list,
    scenarios:                list[dict],
    currently_mapped_ids:     set[str],
    vehicle_info:             dict,
    automation_type:          str,
    assumptions:              list[dict],
) -> str:
    func_gws = _group_functions(function_guideword_links)

    lines = [
        f"Hazard: {hazard_id} — {hazard_name}",
        f"Description: {hazard_description or 'Not provided'}",
    ]
    lines.append(_format_function_block(func_gws))
    lines.append(_format_vehicle_block(vehicle_info, automation_type))
    lines.append(_format_assumptions_block(assumptions))

    mapped_scenarios   = [s for s in scenarios if s["id"] in currently_mapped_ids]
    unmapped_scenarios = [s for s in scenarios if s["id"] not in currently_mapped_ids]

    if mapped_scenarios:
        lines.append(f"\nCurrently Mapped ({len(mapped_scenarios)}):")
        for s in mapped_scenarios:
            lines.append(
                f'  [MAPPED] {s["id"]} | {s.get("type", "—")} | '
                f'{s.get("exposure", "—")} | {s.get("description", "")}'
            )
    else:
        lines.append("\nCurrently Mapped: None")

    if unmapped_scenarios:
        lines.append(f"\nUnmapped ({len(unmapped_scenarios)}):")
        for s in unmapped_scenarios:
            lines.append(
                f'  {s["id"]} | {s.get("type", "—")} | '
                f'{s.get("exposure", "—")} | {s.get("description", "")}'
            )

    lines.append(
        "\nReason per function for each scenario. "
        "Return only ADD or REMOVE changes. Empty arrays if no changes needed."
    )
    return "\n".join(lines)


# =============================================================================
# SINGLE HAZARD RECOMMENDATION ENDPOINT
# =============================================================================

@router.post(
    "/{hara_study_id}/mappings/ai-recommend",
    response_model=AIMappingRecommendResponse,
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

    # ── Fetch study type ──────────────────────────────────────────────────────
    study_type = await _get_study_type(hara_study_id, db)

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

    # ── Branch on study type ──────────────────────────────────────────────────
    if study_type == "sotif":
        fgl    = hazard_doc.get("function_guideword_links", [])
        prompt = _build_sotif_mapping_prompt(
            hazard_id                = hazard_doc.get("hazard_id") or str(hazard_doc["_id"]),
            hazard_name              = hazard_doc.get("name", ""),
            hazard_description       = hazard_doc.get("description", ""),
            function_guideword_links = fgl,
            scenarios                = scenarios,
            vehicle_info             = vehicle_info,
            automation_type          = automation_type,
            assumptions              = assumptions,
        )
        system_prompt = _SOTIF_MAPPING_SYSTEM_PROMPT
    else:
        prompt = _build_mapping_prompt(
            hazard_id          = hazard_doc.get("hazard_id") or str(hazard_doc["_id"]),
            hazard_name        = hazard_doc.get("name", ""),
            hazard_description = hazard_doc.get("description", ""),
            scenarios          = scenarios,
            vehicle_info       = vehicle_info,
            automation_type    = automation_type,
            assumptions        = assumptions,
        )
        system_prompt = _MAPPING_SYSTEM_PROMPT

    try:
        message = await client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=4096, temperature=0,
            system=system_prompt,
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
# BULK RECOMMENDATION ENDPOINT — compressed diff pipeline
# =============================================================================

@router.post(
    "/{hara_study_id}/mappings/ai-recommend-all",
    response_model=AIBulkMappingRecommendResponse,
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

    # ── Fetch study type ──────────────────────────────────────────────────────
    study_type = await _get_study_type(hara_study_id, db)
    logger.info(f"[MAPPING] ai-recommend-all study_type={study_type} hara={hara_study_id}")

    hazard_docs = await db["hara_hazards"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    if not hazard_docs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No hazards found for this study",
        )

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
            "id":                      str(h["_id"]),
            "hazard_id":               h.get("hazard_id", ""),
            "name":                    h.get("name", ""),
            "description":             h.get("description", ""),
            "function_guideword_links": h.get("function_guideword_links", []),
        }
        for h in hazard_docs
    ]

    scenarios = [
        {
            "id":          str(s["_id"]),
            "type":        s.get("type", ""),
            "description": s.get("scenario", "") or s.get("description", ""),
            "exposure":    s.get("exposure", ""),
        }
        for s in scenario_docs
    ]

    valid_scenario_ids = {s["id"] for s in scenarios}

    vehicle_info_doc = await db["hara_vehicle_info"].find_one({"hara_study_id": hara_study_id})
    vehicle_info     = vehicle_info_doc or {}
    automation_type  = vehicle_info.get("automation_type", "")

    raw_assumptions = vehicle_info.get("assumptions") or []
    assumptions = [
        {
            "assumption_id": a.get("assumption_id", str(a.get("_id", "?"))),
            "description":   a.get("description", ""),
        }
        for a in raw_assumptions
        if isinstance(a, dict) and a.get("description", "").strip()
    ]

    mapping_docs = await db["hara_mappings"].find(
        {"hara_study_id": hara_study_id}
    ).to_list(length=None)
    existing_map: dict[str, set[str]] = {}
    for m in mapping_docs:
        hid = m.get("hazard_id", "")
        existing_map[hid] = set(m.get("operating_scenario_ids", []))

    client  = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    results: list[HazardRecommendations] = []

    for hazard in hazards:
        hid              = hazard["id"]
        currently_mapped = existing_map.get(hid, set())
        fgl              = hazard["function_guideword_links"]

        # ── Build prompt based on study type ──────────────────────────────────
        if study_type == "sotif":
            # Full recommendation — AI reasons on all scenarios fresh each run.
            # Avoids ping-pong caused by diff framing where [MAPPED] status
            # changes the AI's reasoning threshold between runs.
            prompt = _build_sotif_mapping_prompt(
                hazard_id                = hazard["hazard_id"],
                hazard_name              = hazard["name"],
                hazard_description       = hazard["description"],
                function_guideword_links = fgl,
                scenarios                = scenarios,
                # currently_mapped_ids     = currently_mapped,
                vehicle_info             = vehicle_info,
                automation_type          = automation_type,
                assumptions              = assumptions,
            )
            system_prompt = _SOTIF_MAPPING_SYSTEM_PROMPT
        else:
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
            system_prompt = _DIFF_MAPPING_SYSTEM_PROMPT

        try:
            message = await client.messages.create(
                model       = "claude-sonnet-4-20250514",
                max_tokens  = 8192,
                temperature = 0,
                system=[{
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            logger.error(f"Anthropic call failed for hazard {hid}: {exc}")
            results.append(HazardRecommendations(hazard_id=hid, recommendations=[]))
            continue

        raw = message.content[0].text

        recs: list[ScenarioRecommendation] = []

        if study_type == "sotif":
            # Full recommendation array — compute add/remove by comparing against current mapping
            try:
                full_recs = _extract_json_array(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                logger.error(f"Malformed JSON for hazard {hid}: {exc}\nRaw: {raw[:300]}")
                results.append(HazardRecommendations(hazard_id=hid, recommendations=[]))
                continue

            for item in full_recs:
                sid        = item.get("scenario_id", "")
                recommended = bool(item.get("recommended", False))
                confidence  = item.get("confidence", "low")
                rationale   = item.get("rationale", "")

                if sid not in valid_scenario_ids:
                    continue

                is_mapped = sid in currently_mapped

                if recommended and not is_mapped:
                    # AI says yes, not yet mapped → add
                    recs.append(ScenarioRecommendation(
                        scenario_id=sid, recommended=True,
                        confidence=confidence, rationale=rationale,
                    ))
                elif not recommended and is_mapped:
                    # AI says no, currently mapped → remove
                    recs.append(ScenarioRecommendation(
                        scenario_id=sid, recommended=False,
                        confidence=confidence, rationale="",
                    ))
                # recommended and already mapped → no change needed
                # not recommended and not mapped → no change needed

        else:
            # ISO 26262 — compressed diff format (unchanged)
            try:
                diff = _extract_json_object(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                logger.error(f"Malformed JSON for hazard {hid}: {exc}\nRaw: {raw[:300]}")
                results.append(HazardRecommendations(hazard_id=hid, recommendations=[]))
                continue

            for item in diff.get("add", []):
                sid        = item.get("i") or item.get("scenario_id", "")
                raw_conf   = item.get("c") or item.get("confidence", "m")
                confidence = _CONFIDENCE_MAP.get(raw_conf, raw_conf if raw_conf in ("high", "medium", "low") else "medium")

                if sid not in valid_scenario_ids or sid in currently_mapped:
                    continue
                recs.append(ScenarioRecommendation(
                    scenario_id=sid, recommended=True, confidence=confidence, rationale="",
                ))

            for item in diff.get("remove", []):
                sid = item if isinstance(item, str) else item.get("i") or item.get("scenario_id", "")
                if sid not in valid_scenario_ids or sid not in currently_mapped:
                    continue
                recs.append(ScenarioRecommendation(
                    scenario_id=sid, recommended=False, confidence="high", rationale="",
                ))

        results.append(HazardRecommendations(hazard_id=hid, recommendations=recs))
        logger.info(
            f"✅ Hazard {hazard['hazard_id']} [{study_type}]: "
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

    existing       = await repo.get_by_hazard(hara_study_id, data.hazard_id)
    old_os_ids     = set(existing.operating_scenario_ids) if existing else set()
    new_os_ids     = set(data.operating_scenario_ids)
    removed_os_ids = old_os_ids - new_os_ids

    result = await repo.upsert(data)

    if removed_os_ids:
        await db["hara_risk_assessments"].delete_many({
            "hara_study_id": hara_study_id,
            "hazard_id":     data.hazard_id,
            "scenario_id":   {"$in": list(removed_os_ids)},
        })

    user_email = await _get_user_email(data.updated_by, db)
    await invalidate_verification(db, hara_study_id)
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
    await invalidate_verification(db, hara_study_id)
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


@router.post("/{hara_study_id}/hazards/{hazard_id}/lock")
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


@router.get("/{hara_study_id}/locks")
async def get_study_locks(hara_study_id: str):
    locks = hazard_lock_manager.get_all_locks_for_study(hara_id=hara_study_id)
    return {"locks": locks}