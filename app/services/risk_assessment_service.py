import asyncio
import json
import logging
import math
import re
from typing import List, Optional

from fastapi import HTTPException, status
import httpx
from motor.motor_asyncio import AsyncIOMotorDatabase
from anthropic import AsyncAnthropic
from app.config import settings

from app.models.risk_assessment import (
    ASILLevel,
    ExposureLevel,
    GenerateAllResponse,
    RiskAssessmentCreate,
    RiskAssessmentResponse,
    RiskAssessmentUpdate,
    AddRiskAssessmentCommentRequest,
    RiskAssessmentCommentInDB,
    compute_asil,
)
from app.repos.risk_assessment_repo import RiskAssessmentRepository


logger = logging.getLogger(__name__)

# ── Batch size for parallel AI calls ─────────────────────────────────────────
_GENERATION_BATCH_SIZE = 10

# ── Controllability int map ───────────────────────────────────────────────────
_C_MAP = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}
_C_INV = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}

# ── Automation types that use weighted controllability ────────────────────────
# Includes old value (driver_in_car_autonomous) for backward compatibility
# with existing MongoDB documents.
_WEIGHTED_CTRL_TYPES = {
    "driver_in_vehicle_autonomous",
    "driver_in_car_autonomous",   # legacy — kept for backward compat
}


def get_anthropic_client() -> AsyncAnthropic:
    if not settings.ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY environment variable is not set")
    return AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)


# =============================================================================
# RAG CONTEXT FETCHER
# Returns (context_block, chunks) — chunks stored in assessment for testing.
# Never raises — all failures degrade gracefully to zero-shot generation.
# =============================================================================

async def _fetch_rag_context(
    hazard_name:          str,
    hazard_description:   str,
    scenario_description: str,
) -> tuple[str, list]:
    """
    Call the SLIKWORKS RAG service to retrieve ISO 26262 context.

    Returns:
        (context_block, chunks)
        context_block: formatted string ready for prompt injection
        chunks:        list of raw chunk dicts for storage/display
    """
    if not settings.RAG_ENABLED:
        logger.info("[RAG] RAG_ENABLED=false — skipping retrieval")
        return "", []

    if not settings.RAG_SERVICE_URL:
        logger.warning("[RAG] RAG_SERVICE_URL not set — skipping retrieval")
        return "", []

    query = (
        f"ISO 26262 Part 3 guidance for: "
        f"Hazard: {hazard_name}. "
        f"{hazard_description or ''}. "
        f"Operating scenario: {scenario_description}"
    ).strip()

    payload = {
        "query":  query,
        "parts":  [1, 3],
        "caller": "hara",
    }

    headers = {}
    if settings.INTERNAL_SECRET:
        headers["X-Internal-Secret"] = settings.INTERNAL_SECRET

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            response = await client.post(
                f"{settings.RAG_SERVICE_URL}/api/v1/retrieve",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

            context_block   = data.get("context_block", "")
            raw_chunks      = data.get("chunks", [])
            chunks_returned = data.get("chunks_returned", 0)
            timed_out       = data.get("timed_out", False)

            if timed_out:
                logger.warning("[RAG] RAG service timed out — falling back to zero-shot")
                return "", []

            if context_block:
                logger.info(f"[RAG] Retrieved {chunks_returned} chunks for prompt injection")
                # Log the first 800 chars of the context block for debugging
                preview = context_block[:800] + ("..." if len(context_block) > 800 else "")
                logger.info(f"[RAG] Context block preview:\n{preview}")
            else:
                logger.info("[RAG] No chunks above threshold — proceeding zero-shot")

            return context_block, raw_chunks

    except httpx.TimeoutException:
        logger.warning("[RAG] Request to RAG service timed out — falling back to zero-shot")
        return "", []
    except Exception as exc:
        logger.error(f"[RAG] RAG service call failed (non-fatal): {exc}")
        return "", []


# =============================================================================
# JSON extraction helper
# =============================================================================

def _extract_json(raw: str) -> dict:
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
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text[:200]}")
    candidate = text[start:end + 1]
    return json.loads(candidate)


# =============================================================================
# SEVERITY SECTION BUILDER
# Returns the appropriate severity guidance based on vehicle type.
# Injected into the user prompt so the system prompt stays cacheable.
# =============================================================================

def _build_severity_section(vehicle_type: str) -> str:
    """
    Returns severity classification guidance appropriate for the vehicle type.
    Delta-v thresholds are only meaningful for passenger cars.
    Other vehicle types use standard S0-S3 descriptors.
    """
    if vehicle_type == "passenger_car":
        return """ISO 26262 Severity scale:
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening injuries (survival probable)
S3 = Life-threatening to fatal injuries (survival uncertain or unlikely)

Severity for passenger cars MUST be grounded in delta-velocity (closing speed between
the vehicle and the struck object/person). Use the following thresholds as your primary reference:

  Front-end collisions (vehicle vs vehicle / infrastructure):
    S3 if delta-v > 40 km/h
    S2 if 20 km/h < delta-v ≤ 40 km/h
    S1 if 7 km/h < delta-v ≤ 20 km/h
    S0 if delta-v ≤ 7 km/h

  Rear-end collisions (vehicle vs vehicle / infrastructure):
    S3 if delta-v > 40 km/h
    S2 if 20 km/h < delta-v ≤ 40 km/h
    S1 if 6 km/h < delta-v ≤ 20 km/h
    S0 if delta-v ≤ 6 km/h

  Side collisions (vehicle vs vehicle / infrastructure):
    S3 if delta-v > 25 km/h
    S2 if 19 km/h < delta-v ≤ 25 km/h
    S1 if 7 km/h < delta-v ≤ 19 km/h
    S0 if delta-v ≤ 7 km/h

  Collision with cyclists:
    S3 if delta-v > 26 km/h
    S2 if 18 km/h < delta-v ≤ 26 km/h
    S1 if 7 km/h < delta-v ≤ 18 km/h
    S0 if delta-v ≤ 7 km/h

  Collision with pedestrians:
    S3 if delta-v > 34 km/h
    S2 if 23 km/h < delta-v ≤ 34 km/h
    S1 if 10 km/h < delta-v ≤ 23 km/h
    S0 if delta-v ≤ 10 km/h

When the scenario does not involve a direct collision, apply S0–S3 descriptors directly.

In severity_rationale: state the collision type, estimate the likely delta-v range,
cite the applicable threshold, and state the resulting severity.
Always state in severity_rationale how vehicle type and max speed influenced delta-v."""

    elif vehicle_type == "motorcycle":
        return """ISO 26262 Severity scale:
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening injuries (survival probable)
S3 = Life-threatening to fatal injuries (survival uncertain or unlikely)

Vehicle type is a MOTORCYCLE. Motorcycles offer no crash protection structure.
Apply severity using the following guidance:
- Even low-speed falls or collisions (>20 km/h) are likely S2 or S3 due to
  direct rider exposure, lack of crumple zones, and helmet-only protection.
- Rider ejection at any speed above 30 km/h should be treated as S3.
- S0 applies only when speed is very low (< 10 km/h) and the rider maintains control.
- Always reference motorcycle-specific vulnerability in severity_rationale."""

    elif vehicle_type in ("mid_size_truck", "heavy_duty_truck_bus"):
        label = "mid-size truck" if vehicle_type == "mid_size_truck" else "heavy duty truck / bus"
        return f"""ISO 26262 Severity scale:
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening injuries (survival probable)
S3 = Life-threatening to fatal injuries (survival uncertain or unlikely)

Vehicle type is a {label.upper()}. Apply severity using the following guidance:
- The vehicle mass amplifies impact forces on other road users significantly.
  A collision that would be S1 for a passenger car may be S2 or S3 for a {label}.
- For collisions where the {label} is the striking vehicle, lean toward higher
  severity due to mass disparity (especially vs passenger cars, cyclists, pedestrians).
- For single-vehicle incidents (rollover, loss of control), consider the elevated
  centre of gravity and cargo hazards.
- Always reference vehicle mass and cargo implications in severity_rationale."""

    else:
        # Unknown / not specified — use generic guidance
        return """ISO 26262 Severity scale:
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening injuries (survival probable)
S3 = Life-threatening to fatal injuries (survival uncertain or unlikely)

Apply the severity level that best reflects the likely injury outcome to occupants
and other road users given the hazardous event and scenario.
Justify your choice in severity_rationale with reference to probable impact energy,
speed, and collision geometry."""


# =============================================================================
# PROMPTS
# =============================================================================

_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer specialising in
Hazard Analysis and Risk Assessment (HARA). Your task is to analyse a hazard-scenario pair
and return a structured JSON object — nothing else, no markdown, no explanation.

The exposure level and exposure rationale are already provided by the user — do NOT generate them.
Severity guidance specific to the vehicle type is provided in the user prompt — follow it exactly.

Output MUST be valid JSON matching this exact schema:
{
  "not_applicable": <true|false>,
  "not_applicable_reason": "<one sentence explaining why this pair is not applicable, or null if applicable>",
  "hazardous_event": "<concise description of what can happen to the driver, passengers or traffic participants if the hazard occurs, or null if not_applicable>",
  "severity": "<S0|S1|S2|S3 or null if not_applicable>",
  "severity_rationale": "<1-2 sentences justifying the severity level, or null if not_applicable>",
  "driver_controllability": "<C0|C1|C2|C3 — controllability from the driver's perspective, or null if not_applicable>",
  "traffic_participant_controllability": "<C0|C1|C2|C3 — controllability from other traffic participants' perspective, or null if not_applicable>",
  "controllability": "<C0|C1|C2|C3 — final controllability value (see rules below), or null if not_applicable>",
  "controllability_rationale": "<1-2 sentences justifying both sub-controllability values and the final result, or null if not_applicable>",
  "safety_goal": "<safety goal statement beginning with Prevent, Avoid, or Ensure — or null if not_applicable or ASIL is QM>",
  "safe_state": "<one sentence describing the vehicle condition with no unreasonable risk — or null if not_applicable or ASIL is QM>"
}

Not Applicable Rules:
- Set not_applicable=true ONLY in these two specific cases:
  * The hazard physically CANNOT manifest due to the laws of physics in this scenario.
    Example: "loss of braking" when vehicle is stationary with ignition off.
  * The hazard occurring would have ZERO consequence to any person under any conceivable
    circumstance in this scenario.
- The scenario description IS the operating context — it is always provided. Never cite
  "no scenario provided" or "cannot be assessed" as a reason. If a scenario exists, assess it.
- Do NOT set not_applicable=true for:
  * Low severity outcomes — assess with S0/S1 and derive QM
  * Low probability or unlikely events — assess with appropriate E level
  * Scenarios with brief descriptions — assess with the information given
  * Any uncertainty — uncertainty means assess with conservative values, not skip
- The bar for not_applicable is extremely high.
  When in doubt: assess with S0, C0 → result will be QM. That is correct behaviour.
- When not_applicable=true: set all other fields to null except not_applicable_reason.
- When not_applicable=false: not_applicable_reason must be null, all other fields must be populated.

User Assumptions:
- The user has provided explicit assumptions about the vehicle, its environment, and operating
  conditions. These assumptions MUST be treated as hard constraints — they define the scope
  and context of the entire HARA study.
- If an assumption directly restricts a scenario (e.g. "vehicle only operates below 30 km/h"),
  apply it when estimating delta-v and severity.
- If an assumption expands risk (e.g. "vehicle carries hazardous cargo"), lean toward higher
  severity ratings and justify it in severity_rationale.
- Always reference the most relevant assumption(s) in your rationale when they influenced
  your assessment. Failure to consider assumptions is a non-conformance under ISO 26262.

Controllability:
Controllability of a hazardous event refers to the ability of the driver or a traffic
participant to avoid harm. Even if one of them (driver / traffic participant) is able to
avoid harm, the hazardous event becomes more controllable.

C0 = Controllable in general
C1 = Simply controllable (>99% of average drivers/participants can avoid harm)
C2 = Normally controllable (90-99% of average drivers/participants can avoid harm)
C3 = Difficult to control (<90% of average drivers/participants can avoid harm)

You must ALWAYS provide both:
  driver_controllability              — can the driver avoid harm? (C0–C3)
  traffic_participant_controllability — can other road users avoid harm? (C0–C3)

Final controllability rules (how to set the "controllability" field):
- For "Driver in Vehicle — Non-Autonomous": set controllability = driver_controllability.
  traffic_participant_controllability is still required but does not affect the final value.
- For "Driver in Vehicle — Autonomous": the final controllability is computed server-side
  as the ceiling of the weighted average of both sub-values (50/50 weight).
  Still provide your best estimate in the "controllability" field — the server will override it.
- For "Driver not in Vehicle — Autonomous": set controllability = traffic_participant_controllability,
  as there is no driver to intervene. The driver_controllability should be C3 in this case.

When automation type is provided:
- "Driver in Vehicle — Non-Autonomous": standard controllability reasoning applies.
- "Driver in Vehicle — Autonomous": the vehicle may intervene but human override is limited;
  lean toward C2 or C3 for driver_controllability.
- "Driver not in Vehicle — Autonomous": no driver present; set driver_controllability=C3
  and weight traffic_participant_controllability heavily.
Always reference the automation type in controllability_rationale.

Safety Goal Rules:
- If the computed ASIL is QM: set safety_goal=null and safe_state=null.
- If ASIL is A, B, C, or D: generate a safety goal that:
  * Begins with "Prevent", "Avoid", or "Ensure"
  * Addresses the ROOT hazardous behaviour at the highest abstraction level
  * Do not include scenario-specific details such as speed, road type, location,
    or operating conditions — the goal must apply across all scenarios for this hazard
  * Is solution-agnostic
  * Is a single, clear, concise sentence

Safe State Rules:
- If the computed ASIL is QM: set safe_state=null.
- If ASIL is A, B, C, or D: generate a safe state that:
  * Describes the vehicle condition with no unreasonable risk
  * Is written at a high abstraction level
  * Is solution-agnostic
  * Is a single, clear, concise sentence"""


def _build_user_prompt(
    hazard_id:            str,
    hazard_name:          str,
    hazard_description:   str,
    scenario_description: str,
    exposure:             str,
    exposure_rationale:   str,
    vehicle_info:         dict,
    automation_type:      str,
    assumptions:          list[str],
    vehicle_type:         str = "",
    rag_context:          str = "",
) -> str:
    # ── Vehicle info block ────────────────────────────────────────────────────
    vehicle_block = ""
    if vehicle_info:
        lines = []
        if vehicle_info.get("vehicle_type"):
            lines.append(f"  Vehicle Type: {vehicle_info['vehicle_type']}")
        if vehicle_info.get("max_speed") is not None:
            lines.append(f"  Max Speed: {vehicle_info['max_speed']} km/h")
        if vehicle_info.get("max_acceleration") is not None:
            lines.append(f"  Max Acceleration: {vehicle_info['max_acceleration']} m/s²")
        if vehicle_info.get("max_deceleration") is not None:
            lines.append(f"  Max Deceleration: {vehicle_info['max_deceleration']} m/s²")
        if lines:
            vehicle_block = "\nVehicle Information:\n" + "\n".join(lines)

    # ── Automation block ──────────────────────────────────────────────────────
    automation_block = ""
    if automation_type:
        # Map stored values to human-readable labels for the prompt
        _automation_labels = {
            "driver_in_vehicle_autonomous":     "Driver in Vehicle — Autonomous",
            "driver_in_car_autonomous":         "Driver in Vehicle — Autonomous",   # legacy
            "driver_in_vehicle_non_autonomous": "Driver in Vehicle — Non-Autonomous",
            "driver_in_car_non_autonomous":     "Driver in Vehicle — Non-Autonomous",  # legacy
            "driver_not_in_vehicle_autonomous": "Driver not in Vehicle — Autonomous",
            "driver_not_in_car_autonomous":     "Driver not in Vehicle — Autonomous",  # legacy
        }
        label = _automation_labels.get(automation_type, automation_type)
        automation_block = f"\nVehicle Automation Type: {label}"

    # ── Assumptions block ─────────────────────────────────────────────────────
    assumptions_block = ""
    if assumptions:
        lines = [f"  {i+1}. {a}" for i, a in enumerate(assumptions)]
        assumptions_block = (
            "\nUser-Defined Assumptions (MUST be treated as hard constraints — "
            "reference the most relevant ones in your rationale):\n"
            + "\n".join(lines)
        )

    # ── Severity guidance — vehicle-type specific ─────────────────────────────
    severity_section = _build_severity_section(vehicle_type)

    # ── RAG context block ─────────────────────────────────────────────────────
    rag_block = ""
    if rag_context:
        rag_block = f"\n\n{rag_context}"

    return f"""Hazard ID: {hazard_id}
Hazard Name: {hazard_name}
Hazard Description: {hazard_description or 'Not provided'}
Operating Scenario: {scenario_description}

User-provided Exposure Level: {exposure}
User-provided Exposure Rationale: {exposure_rationale}
{vehicle_block}{automation_block}{assumptions_block}

{severity_section}{rag_block}

Perform the HARA assessment for this hazard-scenario pair."""


# =============================================================================
# DEDUP PROMPT
# =============================================================================

_DEDUP_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.
You are given a list of safety goals and their associated safe states generated for a HARA study.
Your task is to identify groups of goals that express the same or sufficiently similar safety
intent and consolidate them.

Return ONLY a valid JSON array — no markdown, no explanation, no preamble:
[
  {
    "member_ids": ["SG-001", "SG-003"],
    "canonical_goal": "<best-worded single goal statement that covers all members>",
    "canonical_safe_state": "<best-worded single safe state that applies to all members>"
  }
]

Merging rules:
- Merge aggressively: if two goals address the same root hazardous behaviour, merge them
  even if the wording or scenario context differs. The test is: would a single canonical
  goal reasonably cover all members? If yes, merge.
- Do NOT merge goals that address fundamentally different hazardous behaviours.
- Every safety goal ID in the input must appear in exactly one group in the output.
- A group with one member means that goal is unique — still include it.

Output quality rules:
- canonical_goal must begin with "Prevent", "Avoid", or "Ensure"
- canonical_goal must be solution-agnostic, single sentence, high abstraction
- canonical_safe_state must be solution-agnostic, single sentence"""


def _build_dedup_prompt(goals: list[dict]) -> str:
    lines = [f"Safety goals to deduplicate ({len(goals)} total):"]
    for g in goals:
        lines.append(f"  {g['safety_goal_id']}:")
        lines.append(f"    Goal:       {g['safety_goal']}")
        lines.append(f"    Safe State: {g.get('safe_state') or 'Not defined'}")
    lines.append("\nIdentify duplicate/overlapping goals and return merge groups.")
    return "\n".join(lines)


# =============================================================================
# SERVICE
# =============================================================================

class RiskAssessmentService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.repo          = RiskAssessmentRepository(db)
        self.hazards_col   = db["hara_hazards"]
        self.scenarios_col = db["hara_operating_scenarios"]
        self.mappings_col  = db["hara_mappings"]
        self.studies_col   = db["hara_vehicle_info"]

    def _to_response(self, assessment) -> RiskAssessmentResponse:
        data = assessment.model_dump(by_alias=True)
        if "_id" in data:
            data["id"] = str(data.pop("_id"))
        elif "id" in data and not isinstance(data["id"], str):
            data["id"] = str(data["id"])
        return RiskAssessmentResponse(**data)

    @staticmethod
    def _recompute_asil(changes: dict, existing) -> dict:
        e = changes.get("exposure")        or (existing.exposure        if existing else None)
        s = changes.get("severity")        or (existing.severity        if existing else None)
        c = changes.get("controllability") or (existing.controllability if existing else None)
        if e and s and c:
            changes["asil"] = compute_asil(e, s, c)
        return changes

    # ── Weighted controllability ──────────────────────────────────────────────

    @staticmethod
    def _compute_weighted_controllability(
        driver_c: Optional[str],
        traffic_c: Optional[str],
    ) -> Optional[str]:
        """
        Compute the ceiling of the 50/50 weighted average of two C values.
        Returns None if either input is missing or invalid.
        """
        if not driver_c or not traffic_c:
            return None
        dc = _C_MAP.get(driver_c)
        tc = _C_MAP.get(traffic_c)
        if dc is None or tc is None:
            return None
        weighted = math.ceil((dc + tc) / 2)
        weighted = max(0, min(3, weighted))   # clamp to 0–3
        return _C_INV[weighted]

    # ── Comments ──────────────────────────────────────────────────────────────

    async def add_comment(
        self, assessment_id: str, data: AddRiskAssessmentCommentRequest
    ) -> RiskAssessmentResponse:
        existing = await self.repo.get_by_id(assessment_id)
        if not existing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
        comment = RiskAssessmentCommentInDB(
            user_id=data.user_id, user_name=data.user_name,
            text=data.text, parent_id=data.parent_id,
        )
        updated = await self.repo.add_comment(assessment_id, comment)
        return self._to_response(updated)

    async def update_comments(self, assessment_id: str, comments: list) -> RiskAssessmentResponse:
        existing = await self.repo.get_by_id(assessment_id)
        if not existing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
        serialized = [c.model_dump() if hasattr(c, "model_dump") else c for c in comments]
        updated = await self.repo.update_comments(assessment_id, serialized)
        return self._to_response(updated)

    # ── Pass 2: deduplication ─────────────────────────────────────────────────

    async def _deduplicate_safety_goals(self, hara_study_id: str) -> None:
        def sg_sort_key(sg_id: str) -> int:
            try:
                return int(sg_id.split("-")[1])
            except (IndexError, ValueError):
                return 9999

        goals = await self.repo.get_existing_safety_goals(hara_study_id)
        if len(goals) <= 1:
            if len(goals) == 1 and goals[0]["safety_goal_id"] != "SG-001":
                await self.repo.bulk_remap_safety_goals(
                    hara_study_id,
                    {goals[0]["safety_goal_id"]: {
                        "new_id": "SG-001", "new_text": goals[0]["safety_goal"],
                        "new_safe_state": goals[0].get("safe_state"),
                    }},
                )
            return

        client = get_anthropic_client()
        prompt = _build_dedup_prompt(goals)

        try:
            message = await client.messages.create(
                model="claude-sonnet-4-20250514", max_tokens=2048, temperature=0,
                system=[{
                    "type": "text",
                    "text": _DEDUP_SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            logger.error(f"Dedup AI call failed: {exc}")
            return

        raw = message.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            groups = json.loads(raw)
        except json.JSONDecodeError:
            logger.error(f"Dedup AI returned malformed JSON: {raw[:300]}")
            return

        merge_remap: dict[str, dict] = {}
        for group in groups:
            member_ids           = group.get("member_ids", [])
            canonical_text       = group.get("canonical_goal", "")
            canonical_safe_state = group.get("canonical_safe_state")
            if not member_ids:
                continue
            canonical_id = min(member_ids, key=sg_sort_key)
            for mid in member_ids:
                merge_remap[mid] = {
                    "new_id": canonical_id, "new_text": canonical_text,
                    "new_safe_state": canonical_safe_state,
                }

        if merge_remap:
            await self.repo.bulk_remap_safety_goals(hara_study_id, merge_remap)

        goals_after        = await self.repo.get_existing_safety_goals(hara_study_id)
        goals_after_sorted = sorted(goals_after, key=lambda g: sg_sort_key(g["safety_goal_id"]))

        renumber_remap: dict[str, dict] = {}
        for i, g in enumerate(goals_after_sorted, start=1):
            new_id = f"SG-{i:03d}"
            if g["safety_goal_id"] != new_id:
                renumber_remap[g["safety_goal_id"]] = {
                    "new_id": new_id, "new_text": g["safety_goal"],
                    "new_safe_state": g.get("safe_state"),
                }

        if renumber_remap:
            await self.repo.bulk_remap_safety_goals(hara_study_id, renumber_remap)

    # ── Pass 1: single pair generation ───────────────────────────────────────

    async def _generate_single(
        self,
        hara_study_id:        str,
        hazard_id:            str,
        hazard_name:          str,
        hazard_description:   str,
        scenario_id:          str,
        scenario_description: str,
        exposure:             ExposureLevel,
        exposure_rationale:   str,
        safety_goal_sequence: int,
        vehicle_info:         dict,
        automation_type:      str,
        assumptions:          list[str],
        existing,
    ) -> RiskAssessmentResponse:
        client = get_anthropic_client()

        # ── RAG context retrieval ─────────────────────────────────────────────
        rag_context, rag_chunks = await _fetch_rag_context(
            hazard_name=hazard_name,
            hazard_description=hazard_description,
            scenario_description=scenario_description,
        )

        vehicle_type = vehicle_info.get("vehicle_type", "") or ""

        prompt = _build_user_prompt(
            hazard_id, hazard_name, hazard_description,
            scenario_description, exposure, exposure_rationale,
            vehicle_info, automation_type, assumptions,
            vehicle_type=vehicle_type,
            rag_context=rag_context,
        )

        message = await client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=1024,
            system=[{
                "type": "text",
                "text": _SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": prompt}],
        )

        raw = message.content[0].text.strip()

        try:
            ai_data = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Malformed JSON for hazard {hazard_id}/{scenario_id}: {raw[:120]}"
            ) from exc

        # ── Not applicable ────────────────────────────────────────────────────
        if ai_data.get("not_applicable"):
            logger.info(f"ℹ️ Pair {hazard_id}/{scenario_id} marked N/A: {ai_data.get('not_applicable_reason')}")
            changes = {
                "exposure":                  exposure,
                "exposure_rationale":        exposure_rationale,
                "not_applicable":            True,
                "not_applicable_reason":     ai_data.get("not_applicable_reason"),
                "hazardous_event":           None,
                "severity":                  None,
                "severity_rationale":        None,
                "controllability":           None,
                "controllability_rationale": None,
                "asil":                      None,
                "safety_goal":               None,
                "safety_goal_id":            None,
                "safe_state":                None,
                "is_generated":              True,
                "status":                    "in_progress",
                "rag_chunks":                rag_chunks if rag_chunks else None,
            }
            if existing:
                updated = await self.repo.update_fields(str(existing.id), changes)
                return self._to_response(updated)
            else:
                created = await self.repo.create(RiskAssessmentCreate(
                    hara_study_id=hara_study_id, hazard_id=hazard_id,
                    scenario_id=scenario_id, **changes,
                ))
                return self._to_response(created)

        # ── Normal assessment ─────────────────────────────────────────────────
        s = ai_data.get("severity")

        # ── Controllability — weighted average for driver_in_vehicle_autonomous ─
        driver_c  = ai_data.get("driver_controllability")
        traffic_c = ai_data.get("traffic_participant_controllability")

        if automation_type in _WEIGHTED_CTRL_TYPES:
            # Server-side weighted average — ceiling of 50/50
            c = self._compute_weighted_controllability(driver_c, traffic_c)
            if c is None:
                # Fallback to Claude's single value if sub-values missing
                c = ai_data.get("controllability")
            logger.info(
                f"[CTRL] Weighted avg for {hazard_id}/{scenario_id}: "
                f"driver={driver_c}, traffic={traffic_c} → {c}"
            )
        elif automation_type in ("driver_not_in_vehicle_autonomous", "driver_not_in_car_autonomous"):
            # No driver — use traffic participant controllability
            c = traffic_c or ai_data.get("controllability")
        else:
            # Standard: use driver controllability
            c = driver_c or ai_data.get("controllability")

        # ── ASIL — always server-side ─────────────────────────────────────────
        asil: Optional[str] = compute_asil(exposure, s, c) if (s and c) else None

        # ── QM enforcement ────────────────────────────────────────────────────
        # ASILLevel is a Literal not an Enum — compare against the string "QM"
        is_qm = (asil is None or asil == "QM")
        sg_id = f"SG-{safety_goal_sequence:03d}" if not is_qm else None

        changes = {
            "exposure":                  exposure,
            "exposure_rationale":        exposure_rationale,
            "not_applicable":            False,
            "not_applicable_reason":     None,
            "hazardous_event":           ai_data.get("hazardous_event"),
            "severity":                  s,
            "severity_rationale":        ai_data.get("severity_rationale"),
            "controllability":           c,
            "controllability_rationale": ai_data.get("controllability_rationale"),
            "asil":                      asil,
            "safety_goal":               None if is_qm else ai_data.get("safety_goal"),
            "safety_goal_id":            None if is_qm else sg_id,
            "safe_state":                None if is_qm else ai_data.get("safe_state"),
            "is_generated":              True,
            "status":                    "in_progress",
            "rag_chunks":                rag_chunks if rag_chunks else None,
        }

        if existing:
            updated = await self.repo.update_fields(str(existing.id), changes)
            return self._to_response(updated)
        else:
            created = await self.repo.create(RiskAssessmentCreate(
                hara_study_id=hara_study_id, hazard_id=hazard_id,
                scenario_id=scenario_id, **changes,
            ))
            return self._to_response(created)

    # ── Generate all (two-pass, batched) ──────────────────────────────────────

    async def generate_all(self, hara_study_id: str, force: bool = False) -> GenerateAllResponse:

        hazard_docs = await self.hazards_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)
        print(f"🔍 Hazards found: {len(hazard_docs)}")

        if not hazard_docs:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No hazards found. Add hazards before generating risk assessments.",
            )

        mapping_docs = await self.mappings_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)

        hazard_to_scenarios: dict[str, list[str]] = {}
        for m in mapping_docs:
            hid = m.get("hazard_id")
            for sid in m.get("operating_scenario_ids", []):
                hazard_to_scenarios.setdefault(hid, []).append(str(sid))

        scenario_docs = await self.scenarios_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)
        scenario_map = {str(s["_id"]): s for s in scenario_docs}

        vehicle_info_doc = await self.studies_col.find_one({"hara_study_id": hara_study_id})
        vehicle_info     = vehicle_info_doc or {}
        automation_type  = vehicle_info.get("automation_type", "")

        raw_assumptions = vehicle_info.get("assumptions") or []
        assumptions: list[str] = [
            a.get("description", "")
            for a in raw_assumptions
            if isinstance(a, dict) and a.get("description", "").strip()
        ]

        existing_docs = await self.repo.get_by_study(hara_study_id)
        existing_map: dict[str, object] = {
            f"{a.hazard_id}:{a.scenario_id}": a
            for a in existing_docs
        }

        next_sg    = await self.repo.get_next_safety_goal_sequence(hara_study_id)
        sg_counter = next_sg
        tasks      = []
        skipped    = 0
        missing_exposure = 0

        for hazard in hazard_docs:
            mongo_id     = str(hazard["_id"])
            scenario_ids = hazard_to_scenarios.get(mongo_id, [])
            hid          = hazard.get("hazard_id") or mongo_id

            for sid in scenario_ids:
                scenario = scenario_map.get(sid)
                if not scenario:
                    continue

                exposure           = scenario.get("exposure")
                exposure_rationale = scenario.get("exposure_rationale")

                if not exposure:
                    logger.warning(f"⚠️ Skipping {hid}/{sid} — exposure not set")
                    missing_exposure += 1
                    continue

                existing = existing_map.get(f"{hid}:{sid}")

                if existing and existing.is_generated and not force:
                    skipped += 1
                    continue

                tasks.append((
                    hara_study_id,
                    hid,
                    hazard.get("name", ""),
                    hazard.get("description", ""),
                    sid,
                    scenario.get("scenario", "") or scenario.get("description", ""),
                    exposure,
                    exposure_rationale or "",
                    sg_counter,
                    vehicle_info,
                    automation_type,
                    assumptions,
                    existing,
                ))
                sg_counter += 1

        print(f"🔍 tasks={len(tasks)}, skipped={skipped}, missing_exposure={missing_exposure}")

        if not tasks:
            all_assessments = await self.repo.get_by_study(hara_study_id)
            return GenerateAllResponse(
                generated=0, skipped=skipped, failed=0,
                missing_exposure=missing_exposure,
                results=[self._to_response(r) for r in all_assessments],
            )

        async def _safe_generate(args):
            try:
                return await self._generate_single(*args), None
            except Exception as exc:
                logger.error(f"❌ Generation failed for {args[1]}/{args[4]}: {exc}")
                return None, str(exc)

        raw_results = []
        for batch_start in range(0, len(tasks), _GENERATION_BATCH_SIZE):
            batch = tasks[batch_start: batch_start + _GENERATION_BATCH_SIZE]
            batch_results = await asyncio.gather(*[_safe_generate(t) for t in batch])
            raw_results.extend(batch_results)
            print(f"🔍 Batch {batch_start // _GENERATION_BATCH_SIZE + 1} complete "
                  f"({batch_start + len(batch)}/{len(tasks)})")

        generated_items      = []
        not_applicable_count = 0
        failed_count         = 0
        for result, err in raw_results:
            if err:
                failed_count += 1
            else:
                generated_items.append(result)
                if result and getattr(result, "not_applicable", False):
                    not_applicable_count += 1

        applicable_count = len(generated_items) - not_applicable_count
        if applicable_count > 0:
            try:
                await self._deduplicate_safety_goals(hara_study_id)
            except Exception as exc:
                logger.error(f"Safety goal deduplication failed (non-fatal): {exc}")

        all_assessments = await self.repo.get_by_study(hara_study_id)

        print(
            f"🔍 Done — generated={len(generated_items)}, "
            f"not_applicable={not_applicable_count}, skipped={skipped}, "
            f"failed={failed_count}, missing_exposure={missing_exposure}"
        )

        return GenerateAllResponse(
            generated=len(generated_items),
            skipped=skipped,
            failed=failed_count,
            missing_exposure=missing_exposure,
            results=[self._to_response(r) for r in all_assessments],
        )

    # ── CRUD ──────────────────────────────────────────────────────────────────

    async def get_all(self, hara_study_id: str) -> List[RiskAssessmentResponse]:
        assessments = await self.repo.get_by_study(hara_study_id)
        return [self._to_response(a) for a in assessments]

    async def update(
        self, assessment_id: str, data: RiskAssessmentUpdate
    ) -> RiskAssessmentResponse:
        existing = await self.repo.get_by_id(assessment_id)
        if not existing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")

        changes = {
            k: v for k, v in data.model_dump().items()
            if k in data.model_fields_set
        }

        # Only assign a new SG ID when safety_goal is being set to an actual value
        if "safety_goal" in changes and changes.get("safety_goal") and not changes.get("safety_goal_id"):
            next_seq = await self.repo.get_next_safety_goal_sequence(existing.hara_study_id)
            changes["safety_goal_id"] = f"SG-{next_seq:03d}"

        changes = self._recompute_asil(changes, existing)
        updated = await self.repo.update_fields(assessment_id, changes)
        return self._to_response(updated)

    async def delete(self, assessment_id: str) -> dict:
        if not await self.repo.delete(assessment_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
        return {"message": "Risk assessment deleted successfully"}