import asyncio
import json
import logging
import math
import re
from collections import defaultdict
from typing import List, Optional

from bson import ObjectId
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
    compute_unreasonable_risk,
)
from app.repos.risk_assessment_repo import RiskAssessmentRepository


logger = logging.getLogger(__name__)

# ── Batch size for parallel AI calls ─────────────────────────────────────────
_GENERATION_BATCH_SIZE = 10

# ── Controllability int maps ──────────────────────────────────────────────────
_C_MAP = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}
_C_INV = {0: "C0", 1: "C1", 2: "C2", 3: "C3"}

# ── Automation types that use weighted controllability ────────────────────────
_WEIGHTED_CTRL_TYPES = {
    "driver_in_vehicle_autonomous",
    "driver_in_car_autonomous",   # legacy
}


def get_anthropic_client() -> AsyncAnthropic:
    if not settings.ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY environment variable is not set")
    return AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)


# =============================================================================
# RAG CONTEXT FETCHER
# Supports both iso26262 (Parts 1+3) and iso21448 (SOTIF).
# Never raises — all failures degrade gracefully to zero-shot generation.
# =============================================================================

async def _fetch_rag_context(
    hazard_name:          str,
    hazard_description:   str,
    scenario_description: str,
    standard:             str = "iso26262",
) -> tuple[str, list]:
    """
    Call the SLIKWORKS RAG service to retrieve ISO standard context.

    Args:
        standard: "iso26262" (default) or "iso21448".
                  Controls the query template and the Pinecone metadata filter
                  used by the RAG service.

    Returns:
        (context_block, raw_chunks)
        Both are empty on any failure — caller proceeds zero-shot.
    """
    if not settings.RAG_ENABLED:
        logger.info("[RAG] RAG_ENABLED=false — skipping retrieval")
        return "", []

    if not settings.RAG_SERVICE_URL:
        logger.warning("[RAG] RAG_SERVICE_URL not set — skipping retrieval")
        return "", []

    if standard == "iso21448":
        query = (
            f"ISO 21448 SOTIF guidance for: "
            f"Hazard: {hazard_name}. "
            f"{hazard_description or ''}. "
            f"Operating scenario: {scenario_description}"
        ).strip()
        payload = {
            "query":    query,
            "standard": "iso21448",
            "caller":   "hara",
        }
    else:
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
                logger.warning(f"[RAG:{standard}] RAG service timed out — falling back to zero-shot")
                return "", []

            if context_block:
                logger.info(f"[RAG:{standard}] Retrieved {chunks_returned} chunks for prompt injection")
                preview = context_block[:800] + ("..." if len(context_block) > 800 else "")
                logger.info(f"[RAG:{standard}] Context block preview:\n{preview}")
            else:
                logger.info(f"[RAG:{standard}] No chunks above threshold — proceeding zero-shot")

            return context_block, raw_chunks

    except httpx.TimeoutException:
        logger.warning(f"[RAG:{standard}] Request timed out — falling back to zero-shot")
        return "", []
    except Exception as exc:
        logger.error(f"[RAG:{standard}] RAG service call failed (non-fatal): {exc}")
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
# Vehicle-type specific. Injected into user prompt (not system) for cacheability.
# =============================================================================

def _build_severity_section(vehicle_type: str) -> str:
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
        return """Severity scale:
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
        return f"""Severity scale:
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
        return """Severity scale:
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening injuries (survival probable)
S3 = Life-threatening to fatal injuries (survival uncertain or unlikely)

Apply the severity level that best reflects the likely injury outcome to occupants
and other road users given the hazardous event and scenario.
Justify your choice in severity_rationale with reference to probable impact energy,
speed, and collision geometry."""


# =============================================================================
# ISO 26262 PROMPTS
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
  * The hazard occurring would have ZERO consequence to any person under any conceivable circumstance.
- Do NOT set not_applicable=true for low severity outcomes — assess with S0/S1 and derive QM.
- Do NOT set not_applicable=true for uncertainty — assess with conservative values instead.
- The bar for not_applicable is extremely high. When in doubt: assess with S0, C0 → result will be QM.
- When not_applicable=true: set all other fields to null except not_applicable_reason.
- When not_applicable=false: not_applicable_reason must be null, all other fields must be populated.

User Assumptions:
- Treat as hard constraints. Reference the most relevant assumption(s) in your rationale.
- If an assumption restricts a scenario, apply it to delta-v and severity estimation.

Controllability:
C0 = Controllable in general
C1 = Simply controllable (>99% of average drivers/participants can avoid harm)
C2 = Normally controllable (90-99% can avoid harm)
C3 = Difficult to control (<90% can avoid harm)

Always provide both driver_controllability and traffic_participant_controllability.

Final controllability rules:
- Driver in Vehicle — Non-Autonomous: controllability = driver_controllability
- Driver in Vehicle — Autonomous: server computes weighted average; still provide your estimate
- Driver not in Vehicle — Autonomous: controllability = traffic_participant_controllability; driver_controllability = C3

Safety Goal Rules:
- If computed ASIL is QM: set safety_goal=null and safe_state=null.
- If ASIL is A–D: generate a goal beginning with "Prevent", "Avoid", or "Ensure".
  * Addresses the ROOT hazardous behaviour at highest abstraction level.
  * Solution-agnostic, scenario-agnostic, single sentence.

Safe State Rules:
- If ASIL is QM: null. Otherwise: solution-agnostic, single sentence."""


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

    automation_block = ""
    if automation_type:
        _automation_labels = {
            "driver_in_vehicle_autonomous":     "Driver in Vehicle — Autonomous",
            "driver_in_car_autonomous":         "Driver in Vehicle — Autonomous",
            "driver_in_vehicle_non_autonomous": "Driver in Vehicle — Non-Autonomous",
            "driver_in_car_non_autonomous":     "Driver in Vehicle — Non-Autonomous",
            "driver_not_in_vehicle_autonomous": "Driver not in Vehicle — Autonomous",
            "driver_not_in_car_autonomous":     "Driver not in Vehicle — Autonomous",
        }
        label = _automation_labels.get(automation_type, automation_type)
        automation_block = f"\nVehicle Automation Type: {label}"

    assumptions_block = ""
    if assumptions:
        lines = [f"  {i+1}. {a}" for i, a in enumerate(assumptions)]
        assumptions_block = (
            "\nUser-Defined Assumptions (MUST be treated as hard constraints — "
            "reference the most relevant ones in your rationale):\n"
            + "\n".join(lines)
        )

    severity_section = _build_severity_section(vehicle_type)
    rag_block = f"\n\n{rag_context}" if rag_context else ""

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
# SOTIF (ISO 21448) PROMPTS
# =============================================================================

_SOTIF_SYSTEM_PROMPT = """You are an expert ISO 21448 (SOTIF) functional safety engineer
specialising in Hazard Analysis and Risk Assessment for the Safety of the Intended Functionality.

CRITICAL SOTIF CONTEXT:
You are NOT assessing random hardware faults or software errors — that is ISO 26262.
You are assessing whether the INTENDED BEHAVIOUR of the system, when it operates correctly
but INSUFFICIENTLY due to performance limitations, environmental triggering conditions, or
operational design domain boundaries, can lead to a hazard in this operating scenario.

The hazard is associated with specific vehicle functions and their insufficiency modes
(guidewords from a HAZOP analysis). Your assessment must be grounded in whether those
insufficiencies can materialise in the given operating scenario.

The exposure level is already provided by the user — do NOT generate it.
Severity guidance specific to the vehicle type is provided in the user prompt — follow it exactly.

Output MUST be valid JSON matching this exact schema — nothing else, no markdown, no explanation:
{
  "not_applicable": <true|false>,
  "not_applicable_reason": "<one sentence or null>",
  "hazardous_event": "<concise description of harm if the function operates insufficiently in this scenario, or null if not_applicable>",
  "severity": "<S0|S1|S2|S3 or null if not_applicable>",
  "severity_rationale": "<1-2 sentences justifying severity — reference the specific insufficiency mode and how it leads to harm, or null if not_applicable>",
  "driver_controllability": "<C0|C1|C2|C3 or null if not_applicable>",
  "traffic_participant_controllability": "<C0|C1|C2|C3 or null if not_applicable>",
  "controllability": "<C0|C1|C2|C3 or null if not_applicable>",
  "controllability_rationale": "<1-2 sentences or null if not_applicable>",
  "safety_goal": "<goal beginning with Prevent/Avoid/Ensure — or null if not_applicable OR severity=S0 OR controllability=C0>",
  "safe_state": "<one sentence safe vehicle state — or null if not_applicable OR severity=S0 OR controllability=C0>"
}

Not Applicable Rules:
- Set not_applicable=true ONLY when the functional insufficiency physically CANNOT be triggered
  in this scenario under any conditions, OR when it would have zero consequence to any person.
- Do NOT use not_applicable for low-severity outcomes — assess with S0 and derive no safety goal naturally.
- The bar is extremely high. When in doubt: assess conservatively. S0 or C0 will yield no safety goal.
- When not_applicable=true: set all other fields to null except not_applicable_reason.
- When not_applicable=false: not_applicable_reason must be null, all other fields must be populated.

Hazardous Event:
- Describe the harm that results when the function operates INSUFFICIENTLY (not fails completely)
  in this specific operating scenario.
- Reference the specific function and insufficiency mode (guideword) from the provided context.
- The guideword defines the physical nature of the insufficiency — apply it to the function's
  primary output parameter as defined in the HAZOP Guideword Reference below.
- Example: "Lane keeping function activates too late — vehicle drifts into adjacent lane before
  correction, causing sideswipe collision with overtaking vehicle."

HAZOP Guideword Reference — interpret each guideword exactly as defined below.
Apply the definition to the function's PRIMARY OUTPUT. The meaning is fixed and must not
change between scenarios:

NO / NOT:     Complete absence of the intended function. Function never occurs.
              e.g. AEB NO = braking system does not activate at all.

STOPS:        Function begins correctly then ceases mid-operation.
              e.g. AEB STOPS = braking activates then unexpectedly halts during the event.

UNINTENDED:   Function activates without being commanded or required by system conditions.
              e.g. AEB UNINTENDED = braking occurs outside defined operating conditions.

LOCKED:       Function/signal becomes fixed and cannot change despite varying inputs.
              e.g. AEB LOCKED = actuator stuck at fixed braking level, cannot release or vary.

MORE:         Output exceeds intended magnitude, frequency, or duration.
              Applicable to analog-type functions and signals ONLY.
              NOT applicable to activation/deactivation type functions.
              e.g. MORE braking force = excessive deceleration beyond specification.

LESS:         Output is below intended magnitude, frequency, or duration.
              Applicable to analog-type functions and signals ONLY.
              NOT applicable to activation/deactivation type functions.
              e.g. LESS braking force = insufficient deceleration relative to design intent.

EARLY:        Function/event occurs before the intended time.
              e.g. AEB EARLY = braking activates before sensor stabilization or threat confirmation.

LATE:         Function/event occurs after the intended time.
              e.g. AEB LATE = delayed braking response, threat already critical before activation.

REVERSE:      Direction, polarity, sequence, or logical meaning is opposite to design intent.
              e.g. AEB REVERSE = torque sign inversion causing acceleration instead of deceleration.
              e.g. Steering REVERSE = correction applied in wrong direction, amplifying the deviation.

UNEVEN:       Parameter varies inconsistently when uniformity or symmetry is expected.
              Applicable ONLY when symmetry is expected across channels or components.
              e.g. UNEVEN braking = asymmetric brake force left vs right causing yaw.

INTERMITTENT: Function repeatedly starts and stops unpredictably.
              e.g. AEB INTERMITTENT = sporadic braking activation/deactivation cycles during event.

CRITICAL CONSISTENCY RULE:
Each guideword has ONE physical meaning when applied to a given function's output.
That meaning does not change between scenarios in the same assessment batch.
Before assessing any scenario: determine what "[guideword] of [function output]" means
physically (using the definitions above), then apply that same interpretation uniformly
across ALL scenarios. Never re-derive the guideword meaning per scenario.

Severity (same scale as always):
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening (survival probable)
S3 = Life-threatening to fatal (survival uncertain)
Severity guidance specific to vehicle type is provided in the user prompt — follow it exactly.

Controllability:
C0 = Controllable in general
C1 = Simply controllable (>99% can avoid harm)
C2 = Normally controllable (90-99% can avoid harm)
C3 = Difficult to control (<90% can avoid harm)

SOTIF Controllability Calibration:
The key distinction from ISO 26262 is onset — a functional insufficiency is typically
gradual, not sudden. Use this to calibrate across the full scale:

C0 — The insufficiency produces a clearly perceivable signal (warning, sound, or
     noticeable vehicle behaviour change) with sufficient time and space for the driver
     or traffic participant to respond fully. No harm results if normal action is taken.
     Example: minor lane drift on an empty road that the driver immediately corrects.

C1 — Onset is gradual and perceivable. >99% of attentive drivers can detect and respond
     in time. Applies to low-speed scenarios, clear environmental conditions, or
     insufficiencies with obvious physical manifestation that allow easy intervention.
     Example: slight speed creep in adaptive cruise on clear highway — driver notices
     and overrides immediately.

C2 — Onset is gradual but requires active attention to detect. 90-99% of drivers can
     respond. Typical for highway or urban scenarios where the insufficiency develops
     over 1-3 seconds and a monitoring driver would notice but requires deliberate action.
     Example: late AEB activation at moderate speed — most drivers can supplement braking.

C3 — One or more of the following applies:
     * The insufficiency produces a sudden-effective physical outcome despite gradual onset
       (unintended braking, abrupt steering correction, unexpected acceleration).
     * The driver is in an autonomous monitoring role and may be disengaged from active
       driving (out-of-the-loop effect cancels the gradual onset advantage).
     * Environmental conditions (night, rain, tunnel, glare) mask the insufficiency until
       too late to respond.
     * The scenario provides very short time-to-harm (high-speed, close following distance).
     Example: unintended AEB in a tunnel at highway speed — following traffic cannot react.

Automation-type specific guidance:
- Driver in Vehicle — Non-Autonomous: driver is actively engaged. Gradual onset fully
  applies. C0 and C1 are realistic for many SOTIF scenarios — do NOT default to C2/C3
  without specific justification from the scenario.
- Driver in Vehicle — Autonomous: driver is in a monitoring role and may be disengaged.
  The out-of-the-loop effect typically cancels the gradual onset advantage. Default to
  C2 unless the scenario explicitly provides a re-engagement signal. Use C3 if the
  insufficiency produces a sudden physical effect.
- Driver not in Vehicle — Autonomous: set driver_controllability=C3 always. Focus
  entirely on traffic_participant_controllability using the scale above.

Always provide both driver_controllability and traffic_participant_controllability.
Reference the automation type and specific onset characteristics in controllability_rationale.

Final controllability rules:
- Driver in Vehicle — Non-Autonomous: controllability = driver_controllability
- Driver in Vehicle — Autonomous: server computes weighted average; still provide your estimate
- Driver not in Vehicle — Autonomous: controllability = traffic_participant_controllability; driver_controllability = C3

Safety Goal and Safe State Rules:
- If severity=S0 OR controllability=C0: set safety_goal=null, safe_state=null
- Otherwise (severity>S0 AND controllability>C0):
  * safety_goal must begin with "Prevent", "Avoid", or "Ensure"
  * Must address the ROOT functional insufficiency at the highest abstraction level
  * Solution-agnostic, scenario-agnostic, single sentence
  * safe_state: solution-agnostic, single sentence, describes vehicle condition with no unreasonable risk

User Assumptions:
- Treat as hard constraints. Reference the most relevant ones in your rationale."""


def _build_sotif_user_prompt(
    hazard_id:                str,
    hazard_name:              str,
    hazard_description:       str,
    scenario_description:     str,
    exposure:                 str,
    exposure_rationale:       str,
    vehicle_info:             dict,
    automation_type:          str,
    assumptions:              list[str],
    function_guideword_links: list,
    vehicle_type:             str = "",
    rag_context:              str = "",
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
        _automation_labels = {
            "driver_in_vehicle_autonomous":     "Driver in Vehicle — Autonomous",
            "driver_in_car_autonomous":         "Driver in Vehicle — Autonomous",
            "driver_in_vehicle_non_autonomous": "Driver in Vehicle — Non-Autonomous",
            "driver_in_car_non_autonomous":     "Driver in Vehicle — Non-Autonomous",
            "driver_not_in_vehicle_autonomous": "Driver not in Vehicle — Autonomous",
            "driver_not_in_car_autonomous":     "Driver not in Vehicle — Autonomous",
        }
        label = _automation_labels.get(automation_type, automation_type)
        automation_block = f"\nVehicle Automation Type: {label}"

    # ── Assumptions block ─────────────────────────────────────────────────────
    assumptions_block = ""
    if assumptions:
        lines = [f"  {i+1}. {a}" for i, a in enumerate(assumptions)]
        assumptions_block = (
            "\nUser-Defined Assumptions (hard constraints — reference relevant ones in rationale):\n"
            + "\n".join(lines)
        )

    # ── Function × guideword block ────────────────────────────────────────────
    fgl_block = ""
    if function_guideword_links:
        func_gws: dict[str, list[str]] = defaultdict(list)
        for fgl in function_guideword_links:
            fn = fgl.get("function_name") or fgl.get("functionName", "")
            gw = fgl.get("guideword_name") or fgl.get("guidewordName", "")
            if fn and gw and gw not in func_gws[fn]:
                func_gws[fn].append(gw)

        if func_gws:
            fn_count = len(func_gws)
            lines = [
                f"\nFunctions and their insufficiency modes from HAZOP ({fn_count} unique function(s)):",
                "These represent known ways each function can operate insufficiently.",
                "Your hazardous_event and rationale MUST reference the specific function(s) involved.",
                "Apply the guideword definitions from the HAZOP Guideword Reference above.",
            ]
            for fn, gws in func_gws.items():
                lines.append(f"  Function: {fn}")
                for gw in gws:
                    lines.append(f"    • Insufficiency mode: {gw}")
            fgl_block = "\n".join(lines)

    # ── Severity section ──────────────────────────────────────────────────────
    severity_section = _build_severity_section(vehicle_type)

    # ── RAG context block ─────────────────────────────────────────────────────
    rag_block = f"\n\n{rag_context}" if rag_context else ""

    return f"""Hazard ID: {hazard_id}
Hazard Name: {hazard_name}
Hazard Description: {hazard_description or 'Not provided'}
Operating Scenario: {scenario_description}

User-provided Exposure Level: {exposure}
User-provided Exposure Rationale: {exposure_rationale}
{vehicle_block}{automation_block}{assumptions_block}{fgl_block}

{severity_section}{rag_block}

Perform the SOTIF HARA assessment for this hazard-scenario pair.
Focus on functional insufficiency — not fault or failure."""


# =============================================================================
# DEDUP PROMPT (shared by ISO 26262 and SOTIF — operates on goal text only)
# =============================================================================

_DEDUP_SYSTEM_PROMPT = """You are an expert functional safety engineer.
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
  even if the wording or scenario context differs.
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
        self.repo              = RiskAssessmentRepository(db)
        self.hazards_col       = db["hara_hazards"]
        self.scenarios_col     = db["hara_operating_scenarios"]
        self.mappings_col      = db["hara_mappings"]
        self.studies_col       = db["hara_vehicle_info"]
        self.hara_studies_col  = db["hara_studies"]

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

    @staticmethod
    def _compute_weighted_controllability(
        driver_c: Optional[str],
        traffic_c: Optional[str],
    ) -> Optional[str]:
        if not driver_c or not traffic_c:
            return None
        dc = _C_MAP.get(driver_c)
        tc = _C_MAP.get(traffic_c)
        if dc is None or tc is None:
            return None
        weighted = math.ceil((dc + tc) / 2)
        weighted = max(0, min(3, weighted))
        return _C_INV[weighted]

    def _resolve_controllability(
        self,
        ai_data:         dict,
        automation_type: str,
    ) -> Optional[str]:
        """
        Apply controllability rules based on automation type.
        Shared by both ISO 26262 and SOTIF generation paths.
        """
        driver_c  = ai_data.get("driver_controllability")
        traffic_c = ai_data.get("traffic_participant_controllability")

        if automation_type in _WEIGHTED_CTRL_TYPES:
            c = self._compute_weighted_controllability(driver_c, traffic_c)
            if c is None:
                c = ai_data.get("controllability")
            logger.info(f"[CTRL] Weighted avg: driver={driver_c}, traffic={traffic_c} → {c}")
        elif automation_type in ("driver_not_in_vehicle_autonomous", "driver_not_in_car_autonomous"):
            c = traffic_c or ai_data.get("controllability")
        else:
            c = driver_c or ai_data.get("controllability")

        return c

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

    # ── Pass 1: ISO 26262 single-pair generation ──────────────────────────────

    async def _generate_single_iso26262(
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

        rag_context, rag_chunks = await _fetch_rag_context(
            hazard_name=hazard_name,
            hazard_description=hazard_description,
            scenario_description=scenario_description,
            standard="iso26262",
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
            raise ValueError(f"Malformed JSON for {hazard_id}/{scenario_id}: {raw[:120]}") from exc

        if ai_data.get("not_applicable"):
            logger.info(f"ℹ️ Pair {hazard_id}/{scenario_id} N/A: {ai_data.get('not_applicable_reason')}")
            changes = {
                "exposure": exposure, "exposure_rationale": exposure_rationale,
                "not_applicable": True,
                "not_applicable_reason": ai_data.get("not_applicable_reason"),
                "hazardous_event": None, "severity": None, "severity_rationale": None,
                "controllability": None, "controllability_rationale": None,
                "asil": None, "unreasonable_risk": None,
                "safety_goal": None, "safety_goal_id": None, "safe_state": None,
                "is_generated": True, "status": "in_progress",
                "rag_chunks": rag_chunks if rag_chunks else None,
            }
            if existing:
                return self._to_response(await self.repo.update_fields(str(existing.id), changes))
            return self._to_response(await self.repo.create(RiskAssessmentCreate(
                hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
            )))

        s = ai_data.get("severity")
        c = self._resolve_controllability(ai_data, automation_type)

        asil: Optional[str] = compute_asil(exposure, s, c) if (s and c) else None
        is_qm = (asil is None or asil == "QM")
        sg_id = f"SG-{safety_goal_sequence:03d}" if not is_qm else None

        changes = {
            "exposure": exposure, "exposure_rationale": exposure_rationale,
            "not_applicable": False, "not_applicable_reason": None,
            "hazardous_event": ai_data.get("hazardous_event"),
            "severity": s, "severity_rationale": ai_data.get("severity_rationale"),
            "controllability": c,
            "controllability_rationale": ai_data.get("controllability_rationale"),
            "asil": asil,
            "unreasonable_risk": None,
            "safety_goal":    None if is_qm else ai_data.get("safety_goal"),
            "safety_goal_id": None if is_qm else sg_id,
            "safe_state":     None if is_qm else ai_data.get("safe_state"),
            "is_generated": True, "status": "in_progress",
            "rag_chunks": rag_chunks if rag_chunks else None,
        }

        if existing:
            return self._to_response(await self.repo.update_fields(str(existing.id), changes))
        return self._to_response(await self.repo.create(RiskAssessmentCreate(
            hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
        )))

    # ── Pass 1: SOTIF single-pair generation ──────────────────────────────────

    async def _generate_single_sotif(
        self,
        hara_study_id:            str,
        hazard_id:                str,
        hazard_name:              str,
        hazard_description:       str,
        scenario_id:              str,
        scenario_description:     str,
        exposure:                 ExposureLevel,
        exposure_rationale:       str,
        safety_goal_sequence:     int,
        vehicle_info:             dict,
        automation_type:          str,
        assumptions:              list[str],
        existing,
        function_guideword_links: list,
    ) -> RiskAssessmentResponse:
        client = get_anthropic_client()

        rag_context, rag_chunks = await _fetch_rag_context(
            hazard_name=hazard_name,
            hazard_description=hazard_description,
            scenario_description=scenario_description,
            standard="iso21448",
        )

        vehicle_type = vehicle_info.get("vehicle_type", "") or ""
        prompt = _build_sotif_user_prompt(
            hazard_id, hazard_name, hazard_description,
            scenario_description, exposure, exposure_rationale,
            vehicle_info, automation_type, assumptions,
            function_guideword_links or [],
            vehicle_type=vehicle_type,
            rag_context=rag_context,
        )

        message = await client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=1024,
            system=[{
                "type": "text",
                "text": _SOTIF_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": prompt}],
        )

        raw = message.content[0].text.strip()
        try:
            ai_data = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON for {hazard_id}/{scenario_id}: {raw[:120]}") from exc

        if ai_data.get("not_applicable"):
            logger.info(f"ℹ️ SOTIF pair {hazard_id}/{scenario_id} N/A: {ai_data.get('not_applicable_reason')}")
            changes = {
                "exposure": exposure, "exposure_rationale": exposure_rationale,
                "not_applicable": True,
                "not_applicable_reason": ai_data.get("not_applicable_reason"),
                "hazardous_event": None, "severity": None, "severity_rationale": None,
                "controllability": None, "controllability_rationale": None,
                "asil": None, "unreasonable_risk": None,
                "safety_goal": None, "safety_goal_id": None, "safe_state": None,
                "is_generated": True, "status": "in_progress",
                "rag_chunks": rag_chunks if rag_chunks else None,
            }
            if existing:
                return self._to_response(await self.repo.update_fields(str(existing.id), changes))
            return self._to_response(await self.repo.create(RiskAssessmentCreate(
                hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
            )))

        s = ai_data.get("severity")
        c = self._resolve_controllability(ai_data, automation_type)

        unreasonable_risk     = compute_unreasonable_risk(s, c)
        has_unreasonable_risk = unreasonable_risk is True
        sg_id = f"SG-{safety_goal_sequence:03d}" if has_unreasonable_risk else None

        changes = {
            "exposure": exposure, "exposure_rationale": exposure_rationale,
            "not_applicable": False, "not_applicable_reason": None,
            "hazardous_event": ai_data.get("hazardous_event"),
            "severity": s, "severity_rationale": ai_data.get("severity_rationale"),
            "controllability": c,
            "controllability_rationale": ai_data.get("controllability_rationale"),
            "asil":             None,
            "unreasonable_risk": unreasonable_risk,
            "safety_goal":    None if not has_unreasonable_risk else ai_data.get("safety_goal"),
            "safety_goal_id": None if not has_unreasonable_risk else sg_id,
            "safe_state":     None if not has_unreasonable_risk else ai_data.get("safe_state"),
            "is_generated": True, "status": "in_progress",
            "rag_chunks": rag_chunks if rag_chunks else None,
        }

        if existing:
            return self._to_response(await self.repo.update_fields(str(existing.id), changes))
        return self._to_response(await self.repo.create(RiskAssessmentCreate(
            hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
        )))

    # ── Dispatcher ────────────────────────────────────────────────────────────

    async def _generate_single(
        self,
        hara_study_id:            str,
        hazard_id:                str,
        hazard_name:              str,
        hazard_description:       str,
        scenario_id:              str,
        scenario_description:     str,
        exposure:                 ExposureLevel,
        exposure_rationale:       str,
        safety_goal_sequence:     int,
        vehicle_info:             dict,
        automation_type:          str,
        assumptions:              list[str],
        existing,
        function_guideword_links: list = None,
        study_type:               str  = "iso26262",
    ) -> RiskAssessmentResponse:
        if study_type == "sotif":
            return await self._generate_single_sotif(
                hara_study_id, hazard_id, hazard_name, hazard_description,
                scenario_id, scenario_description, exposure, exposure_rationale,
                safety_goal_sequence, vehicle_info, automation_type, assumptions,
                existing, function_guideword_links or [],
            )
        return await self._generate_single_iso26262(
            hara_study_id, hazard_id, hazard_name, hazard_description,
            scenario_id, scenario_description, exposure, exposure_rationale,
            safety_goal_sequence, vehicle_info, automation_type, assumptions,
            existing,
        )

    # ── Generate all (two-pass, batched) ──────────────────────────────────────

    async def generate_all(self, hara_study_id: str, force: bool = False) -> GenerateAllResponse:
        hara_study_doc = await self.hara_studies_col.find_one({"_id": ObjectId(hara_study_id)})
        study_type = hara_study_doc.get("study_type", "iso26262") if hara_study_doc else "iso26262"
        logger.info(f"[GENERATE] study_type={study_type} for hara_study_id={hara_study_id}")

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
            fgl          = hazard.get("function_guideword_links", [])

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
                    fgl,
                    study_type,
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
            batch         = tasks[batch_start: batch_start + _GENERATION_BATCH_SIZE]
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

        hara_study_doc = await self.hara_studies_col.find_one(
            {"_id": ObjectId(existing.hara_study_id)}
        )
        study_type = hara_study_doc.get("study_type", "iso26262") if hara_study_doc else "iso26262"

        if study_type == "sotif":
            s = changes.get("severity")        or existing.severity
            c = changes.get("controllability") or existing.controllability
            if s is not None and c is not None:
                changes["unreasonable_risk"] = compute_unreasonable_risk(s, c)
                has_risk = changes["unreasonable_risk"] is True
                if not has_risk and "safety_goal" not in changes:
                    changes["safety_goal"]    = None
                    changes["safety_goal_id"] = None
                    changes["safe_state"]     = None
            if "safety_goal" in changes and changes.get("safety_goal") and not changes.get("safety_goal_id"):
                next_seq = await self.repo.get_next_safety_goal_sequence(existing.hara_study_id)
                changes["safety_goal_id"] = f"SG-{next_seq:03d}"

        else:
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