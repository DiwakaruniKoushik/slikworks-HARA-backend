import asyncio
from datetime import datetime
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
from app.services.rag_service import _fetch_rag_context
from app.utils.change_tracker import build_change_entry, append_change_log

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
    compute_plr,
    clamp_iso12100_severity,
)
from app.repos.risk_assessment_repo import RiskAssessmentRepository
from app.services.acceptance_criteria_service import AcceptanceCriteriaService

logger = logging.getLogger(__name__)

# ── Fully parallel generation ────────────────────────────────────────────────
#    All tasks fired via one asyncio.gather. Tier 2 limits: 1,000 RPM /
#    ~450k input TPM / ~90k output TPM. The SDK auto-retries on 429s; expect
#    ~30–60s wall-clock for 100 calls due to output-TPM throttling. Comfortably
#    under Railway's 5-minute proxy timeout.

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
STOPS:        Function begins correctly then ceases mid-operation.
UNINTENDED:   Function activates without being commanded or required by system conditions.
LOCKED:       Function/signal becomes fixed and cannot change despite varying inputs.
MORE:         Output exceeds intended magnitude, frequency, or duration. Analog-type only.
LESS:         Output is below intended magnitude, frequency, or duration. Analog-type only.
EARLY:        Function/event occurs before the intended time.
LATE:         Function/event occurs after the intended time.
REVERSE:      Direction, polarity, sequence, or logical meaning is opposite to design intent.
UNEVEN:       Parameter varies inconsistently when uniformity or symmetry is expected.
INTERMITTENT: Function repeatedly starts and stops unpredictably.

CRITICAL CONSISTENCY RULE:
Each guideword has ONE physical meaning when applied to a given function's output.
That meaning does not change between scenarios in the same assessment batch.

Severity guidance specific to vehicle type is provided in the user prompt — follow it exactly.

Controllability:
C0 = Controllable in general
C1 = Simply controllable (>99% can avoid harm)
C2 = Normally controllable (90-99% can avoid harm)
C3 = Difficult to control (<90% can avoid harm)

SOTIF Controllability Calibration:
C0 — Clearly perceivable signal with sufficient time/space. No harm if normal action taken.
C1 — Gradual and perceivable onset. >99% of attentive drivers detect and respond.
C2 — Gradual but requires active attention. 90-99% can respond.
C3 — Sudden-effective outcome, driver disengaged, masked by environment, or very short time-to-harm.

Automation-type specific:
- Non-Autonomous: driver actively engaged. C0/C1 realistic for many SOTIF scenarios.
- Autonomous: driver monitoring. Default C2, use C3 for sudden physical effects.
- Driver not in Vehicle: driver_controllability=C3 always. Focus on traffic participants.

Always provide both driver_controllability and traffic_participant_controllability.

Final controllability rules:
- Non-Autonomous: controllability = driver_controllability
- Autonomous: server computes weighted average; still provide your estimate
- Driver not in Vehicle: controllability = traffic_participant_controllability

Safety Goal and Safe State Rules:
- If severity=S0 OR controllability=C0: safety_goal=null, safe_state=null
- Otherwise: safety_goal begins with Prevent/Avoid/Ensure, solution-agnostic, single sentence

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
            "\nUser-Defined Assumptions (hard constraints — reference relevant ones in rationale):\n"
            + "\n".join(lines)
        )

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
                "Your hazardous_event and rationale MUST reference the specific function(s) involved.",
            ]
            for fn, gws in func_gws.items():
                lines.append(f"  Function: {fn}")
                for gw in gws:
                    lines.append(f"    • Insufficiency mode: {gw}")
            fgl_block = "\n".join(lines)

    severity_section = _build_severity_section(vehicle_type)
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
# ISO 12100 (MACHINERY SAFETY) PROMPTS
# =============================================================================

_ISO12100_SYSTEM_PROMPT = """You are an expert machinery-safety engineer applying ISO 12100 and the
ISO 13849-1 risk graph. You assess a hazard that can occur while a person performs a specific
lifecycle task on a machine. Return a structured JSON object — nothing else, no markdown, no explanation.

The task's FREQUENCY/duration of exposure (F1/F2) is already provided by the user — do NOT generate it.
You determine the Severity of harm and the Possibility of avoiding harm. The required Performance Level
(PLr) is computed by the server from Severity × Frequency × Possibility — do NOT output PLr.

Output MUST be valid JSON matching this exact schema:
{
  "not_applicable": <true|false>,
  "not_applicable_reason": "<one sentence, or null if applicable>",
  "hazardous_event": "<concise description of the harm to the person performing the task if the hazard manifests, or null if not_applicable>",
  "severity": "<S1|S2 or null if not_applicable>",
  "severity_rationale": "<1-2 sentences justifying severity, or null>",
  "possibility_of_avoidance": "<P1|P2 or null if not_applicable>",
  "possibility_rationale": "<1-2 sentences justifying the possibility of avoiding harm, or null>"
}

Severity of harm (ISO 13849-1):
S1 = slight injury, normally reversible (e.g. bruise, minor laceration, recoverable).
S2 = serious injury, normally irreversible, including death (e.g. amputation, crushing, fatal).
Choose S2 whenever the credible worst-case outcome is irreversible or fatal.
Use ONLY S1 or S2 — this is a two-level machinery scale. NEVER output S0, S3, or any
other ISO 26262 four-level value; map fatal outcomes to S2 and slight/reversible ones to S1.

Possibility of avoiding or limiting harm (ISO 13849-1):
P1 = possible under specific conditions (slow onset, hazard is recognisable, room/time to withdraw, trained operator).
P2 = scarcely possible (sudden onset, high speed/energy, no escape route, hazard not perceptible in time).

Not Applicable Rules:
- Set not_applicable=true ONLY when the hazard physically CANNOT occur during this task, or it would
  have zero consequence to any person. The bar is extremely high.
- When not_applicable=true: set all other fields to null except not_applicable_reason.
- When not_applicable=false: not_applicable_reason must be null, all other fields must be populated.

Treat the machine limits and assumptions provided in the user prompt as hard constraints, and
reference the most relevant ones in your rationale."""


def _build_iso12100_user_prompt(
    hazard_id:           str,
    hazard_name:         str,
    hazard_description:  str,
    task_description:    str,
    frequency:           str,
    frequency_rationale: str,
    assumptions:         list[str],
    machine_limits:      list[str],
) -> str:
    assumptions_block = ""
    if assumptions:
        lines = [f"  {i+1}. {a}" for i, a in enumerate(assumptions)]
        assumptions_block = (
            "\nMachine-Information Assumptions (hard constraints — reference relevant ones in rationale):\n"
            + "\n".join(lines)
        )

    limits_block = ""
    if machine_limits:
        lines = [f"  {i+1}. {l}" for i, l in enumerate(machine_limits)]
        limits_block = "\nMachine Limits (use / space / time / other):\n" + "\n".join(lines)

    return f"""Hazard ID: {hazard_id}
Hazard Name: {hazard_name}
Hazard Description: {hazard_description or 'Not provided'}
Lifecycle Task: {task_description}

User-provided Frequency/duration of exposure: {frequency}
User-provided Frequency rationale: {frequency_rationale}
{assumptions_block}{limits_block}

Assess this hazard-task pair: determine the Severity of harm (S1/S2) and the Possibility of
avoiding harm (P1/P2). Do not output PLr — the server computes it."""


# =============================================================================
# DEDUP PROMPT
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
        self.db = db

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

    def _resolve_controllability(self, ai_data: dict, automation_type: str) -> Optional[str]:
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

    # ── Deduplication ─────────────────────────────────────────────────────────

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
                model=settings.LLM_MODEL, max_tokens=8192, temperature=0,
                system=[{"type": "text", "text": _DEDUP_SYSTEM_PROMPT,
                         "cache_control": {"type": "ephemeral"}}],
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

    # ── ISO 26262 single-pair generation ──────────────────────────────────────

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
            hazard_name=hazard_name, hazard_description=hazard_description,
            scenario_description=scenario_description, standard="iso26262",
        )

        vehicle_type = vehicle_info.get("vehicle_type", "") or ""
        prompt = _build_user_prompt(
            hazard_id, hazard_name, hazard_description,
            scenario_description, exposure, exposure_rationale,
            vehicle_info, automation_type, assumptions,
            vehicle_type=vehicle_type, rag_context=rag_context,
        )

        message = await client.messages.create(
            model=settings.LLM_MODEL, max_tokens=8192,
            system=[{"type": "text", "text": _SYSTEM_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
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
            # ── Change tracking (N/A path) ──
            if existing:
                log_entry = build_change_entry(existing, changes, "system:generate_all", "generate_all")
                if log_entry:
                    await append_change_log(self.repo.collection, str(existing.id), log_entry)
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
            "asil": asil, "unreasonable_risk": None,
            "safety_goal":    None if is_qm else ai_data.get("safety_goal"),
            "safety_goal_id": None if is_qm else sg_id,
            "safe_state":     None if is_qm else ai_data.get("safe_state"),
            "is_generated": True, "status": "in_progress",
            "rag_chunks": rag_chunks if rag_chunks else None,
        }

        # ── Change tracking (applicable path) ──
        if existing:
            log_entry = build_change_entry(existing, changes, "system:generate_all", "generate_all")
            if log_entry:
                await append_change_log(self.repo.collection, str(existing.id), log_entry)
            return self._to_response(await self.repo.update_fields(str(existing.id), changes))
        return self._to_response(await self.repo.create(RiskAssessmentCreate(
            hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
        )))

    # ── SOTIF single-pair generation ──────────────────────────────────────────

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
            hazard_name=hazard_name, hazard_description=hazard_description,
            scenario_description=scenario_description, standard="iso21448",
        )

        vehicle_type = vehicle_info.get("vehicle_type", "") or ""
        prompt = _build_sotif_user_prompt(
            hazard_id, hazard_name, hazard_description,
            scenario_description, exposure, exposure_rationale,
            vehicle_info, automation_type, assumptions,
            function_guideword_links or [],
            vehicle_type=vehicle_type, rag_context=rag_context,
        )

        message = await client.messages.create(
            model=settings.LLM_MODEL, max_tokens=8192,
            system=[{"type": "text", "text": _SOTIF_SYSTEM_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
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
            # ── Change tracking (N/A path) ──
            if existing:
                log_entry = build_change_entry(existing, changes, "system:generate_all", "generate_all")
                if log_entry:
                    await append_change_log(self.repo.collection, str(existing.id), log_entry)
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
            "asil": None, "unreasonable_risk": unreasonable_risk,
            "safety_goal":    None if not has_unreasonable_risk else ai_data.get("safety_goal"),
            "safety_goal_id": None if not has_unreasonable_risk else sg_id,
            "safe_state":     None if not has_unreasonable_risk else ai_data.get("safe_state"),
            "is_generated": True, "status": "in_progress",
            "rag_chunks": rag_chunks if rag_chunks else None,
        }

        # ── Change tracking (applicable path) ──
        if existing:
            log_entry = build_change_entry(existing, changes, "system:generate_all", "generate_all")
            if log_entry:
                await append_change_log(self.repo.collection, str(existing.id), log_entry)
            return self._to_response(await self.repo.update_fields(str(existing.id), changes))
        return self._to_response(await self.repo.create(RiskAssessmentCreate(
            hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
        )))

    # ── ISO 12100 single-pair generation ──────────────────────────────────────

    async def _generate_single_iso12100(
        self,
        hara_study_id:       str,
        hazard_id:           str,
        hazard_name:         str,
        hazard_description:  str,
        scenario_id:         str,
        task_description:    str,
        frequency:           str,
        frequency_rationale: str,
        assumptions:         list[str],
        machine_limits:      list[str],
        existing,
    ) -> RiskAssessmentResponse:
        client = get_anthropic_client()

        # NOTE: ISO 12100 generation is NOT RAG-grounded in v1 (grounding deferred);
        # _fetch_rag_context is intentionally not called.
        prompt = _build_iso12100_user_prompt(
            hazard_id, hazard_name, hazard_description,
            task_description, frequency, frequency_rationale,
            assumptions, machine_limits or [],
        )

        message = await client.messages.create(
            model=settings.LLM_MODEL, max_tokens=8192,
            system=[{"type": "text", "text": _ISO12100_SYSTEM_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
        )

        raw = message.content[0].text.strip()
        try:
            ai_data = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON for {hazard_id}/{scenario_id}: {raw[:120]}") from exc

        if ai_data.get("not_applicable"):
            logger.info(f"ℹ️ ISO 12100 pair {hazard_id}/{scenario_id} N/A: {ai_data.get('not_applicable_reason')}")
            changes = {
                "frequency": frequency, "frequency_rationale": frequency_rationale,
                "exposure": None, "exposure_rationale": None,
                "not_applicable": True,
                "not_applicable_reason": ai_data.get("not_applicable_reason"),
                "hazardous_event": None,
                "severity": None, "severity_rationale": None,
                "possibility_of_avoidance": None, "possibility_rationale": None,
                "controllability": None, "controllability_rationale": None,
                "asil": None, "unreasonable_risk": None, "plr": None,
                "safety_goal": None, "safety_goal_id": None, "safe_state": None,
                "is_generated": True, "status": "in_progress",
                "rag_chunks": None,
            }
            if existing:
                log_entry = build_change_entry(existing, changes, "system:generate_all", "generate_all")
                if log_entry:
                    await append_change_log(self.repo.collection, str(existing.id), log_entry)
                return self._to_response(await self.repo.update_fields(str(existing.id), changes))
            return self._to_response(await self.repo.create(RiskAssessmentCreate(
                hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
            )))

        s   = clamp_iso12100_severity(ai_data.get("severity"))   # 2-level S1/S2 only
        p   = ai_data.get("possibility_of_avoidance")
        plr = compute_plr(s, frequency, p)   # frequency is the user-provided task input

        changes = {
            "frequency": frequency, "frequency_rationale": frequency_rationale,
            "exposure": None, "exposure_rationale": None,
            "not_applicable": False, "not_applicable_reason": None,
            "hazardous_event": ai_data.get("hazardous_event"),
            "severity": s, "severity_rationale": ai_data.get("severity_rationale"),
            "possibility_of_avoidance": p,
            "possibility_rationale": ai_data.get("possibility_rationale"),
            "controllability": None, "controllability_rationale": None,
            "asil": None, "unreasonable_risk": None, "plr": plr,
            "safety_goal": None, "safety_goal_id": None, "safe_state": None,
            "is_generated": True, "status": "in_progress",
            "rag_chunks": None,
        }
        if existing:
            log_entry = build_change_entry(existing, changes, "system:generate_all", "generate_all")
            if log_entry:
                await append_change_log(self.repo.collection, str(existing.id), log_entry)
            return self._to_response(await self.repo.update_fields(str(existing.id), changes))
        return self._to_response(await self.repo.create(RiskAssessmentCreate(
            hara_study_id=hara_study_id, hazard_id=hazard_id, scenario_id=scenario_id, **changes,
        )))

    # ── Dispatcher ────────────────────────────────────────────────────────────

    async def _generate_single(
        self, hara_study_id: str, hazard_id: str, hazard_name: str,
        hazard_description: str, scenario_id: str, scenario_description: str,
        exposure: ExposureLevel, exposure_rationale: str,
        safety_goal_sequence: int, vehicle_info: dict, automation_type: str,
        assumptions: list[str], existing,
        function_guideword_links: list = None, study_type: str = "iso26262",
        frequency: Optional[str] = None, frequency_rationale: str = "",
        machine_limits: list = None,
    ) -> RiskAssessmentResponse:
        if study_type == "sotif":
            return await self._generate_single_sotif(
                hara_study_id, hazard_id, hazard_name, hazard_description,
                scenario_id, scenario_description, exposure, exposure_rationale,
                safety_goal_sequence, vehicle_info, automation_type, assumptions,
                existing, function_guideword_links or [],
            )
        if study_type == "iso12100":
            return await self._generate_single_iso12100(
                hara_study_id, hazard_id, hazard_name, hazard_description,
                scenario_id, scenario_description, frequency, frequency_rationale,
                assumptions, machine_limits or [], existing,
            )
        return await self._generate_single_iso26262(
            hara_study_id, hazard_id, hazard_name, hazard_description,
            scenario_id, scenario_description, exposure, exposure_rationale,
            safety_goal_sequence, vehicle_info, automation_type, assumptions,
            existing,
        )

    # ── Generate all ──────────────────────────────────────────────────────────

    async def generate_all(self, hara_study_id: str, force: bool = False) -> GenerateAllResponse:
        hara_study_doc = await self.hara_studies_col.find_one({"_id": ObjectId(hara_study_id)})
        study_type = hara_study_doc.get("study_type", "iso26262") if hara_study_doc else "iso26262"
        logger.info(f"[GENERATE] study_type={study_type} for hara_study_id={hara_study_id}")

        hazard_docs = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(length=None)
        logger.info(f"[generate] hazards found: {len(hazard_docs)}")

        if not hazard_docs:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No hazards found. Add hazards before generating risk assessments.",
            )

        mapping_docs = await self.mappings_col.find({"hara_study_id": hara_study_id}).to_list(length=None)
        hazard_to_scenarios: dict[str, list[str]] = {}
        for m in mapping_docs:
            hid = m.get("hazard_id")
            for sid in m.get("operating_scenario_ids", []):
                hazard_to_scenarios.setdefault(hid, []).append(str(sid))

        scenario_docs = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(length=None)
        scenario_map = {str(s["_id"]): s for s in scenario_docs}

        is_iso12100 = study_type == "iso12100"
        machine_limits: list[str] = []
        assumptions: list[str] = []
        if is_iso12100:
            # Machinery context: assumptions from hara_machine_info, limits from
            # hara_machine_limits. No vehicle profile / automation type.
            mi_doc = await self.db["hara_machine_info"].find_one({"hara_study_id": hara_study_id})
            ml_doc = await self.db["hara_machine_limits"].find_one({"hara_study_id": hara_study_id})
            vehicle_info    = {}
            automation_type = ""
            assumptions = [
                a.get("description", "")
                for a in ((mi_doc or {}).get("assumptions") or [])
                if isinstance(a, dict) and a.get("description", "").strip()
            ]
            machine_limits = [
                l.get("description", "")
                for l in ((ml_doc or {}).get("limits") or [])
                if isinstance(l, dict) and l.get("description", "").strip()
            ]
        else:
            vehicle_info_doc = await self.studies_col.find_one({"hara_study_id": hara_study_id})
            vehicle_info     = vehicle_info_doc or {}
            automation_type  = vehicle_info.get("automation_type", "")
            assumptions = [
                a.get("description", "")
                for a in (vehicle_info.get("assumptions") or [])
                if isinstance(a, dict) and a.get("description", "").strip()
            ]

        existing_docs = await self.repo.get_by_study(hara_study_id)
        existing_map: dict[str, object] = {
            f"{a.hazard_id}:{a.scenario_id}": a for a in existing_docs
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
                if is_iso12100:
                    # ISO 12100 lifecycle tasks carry frequency (F1/F2), not exposure.
                    frequency           = scenario.get("frequency")
                    frequency_rationale = scenario.get("frequency_rationale")
                    if not frequency:
                        logger.warning(f"⚠️ Skipping {hid}/{sid} — frequency not set")
                        missing_exposure += 1
                        continue
                    exposure = None
                    exposure_rationale = None
                else:
                    exposure           = scenario.get("exposure")
                    exposure_rationale = scenario.get("exposure_rationale")
                    if not exposure:
                        logger.warning(f"⚠️ Skipping {hid}/{sid} — exposure not set")
                        missing_exposure += 1
                        continue
                    frequency = None
                    frequency_rationale = None
                existing = existing_map.get(f"{hid}:{sid}")
                if existing and existing.is_generated and not force:
                    skipped += 1
                    continue
                tasks.append((
                    hara_study_id, hid, hazard.get("name", ""), hazard.get("description", ""),
                    sid, scenario.get("scenario", "") or scenario.get("description", ""),
                    exposure, exposure_rationale or "", sg_counter,
                    vehicle_info, automation_type, assumptions, existing, fgl, study_type,
                    frequency, frequency_rationale or "", machine_limits,
                ))
                sg_counter += 1

        logger.info(f"[generate] tasks={len(tasks)}, skipped={skipped}, missing_exposure={missing_exposure}")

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

        # ── Fully parallel: fire every task at once via a single asyncio.gather.
        #    The Anthropic SDK auto-retries on 429s with exponential backoff,
        #    so output-TPM throttling is handled transparently.
        logger.info(f"[generate] firing {len(tasks)} parallel LLM calls")
        raw_results = await asyncio.gather(*[_safe_generate(t) for t in tasks])
        logger.info(f"[generate] all {len(tasks)} calls returned")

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

        # ── Pass 2: Generate AC for SOTIF studies ─────────────────────────
        ac_generated = 0
        ac_failed    = 0
        if study_type == "sotif" and applicable_count > 0:
            vt = vehicle_info.get("vehicle_type") if vehicle_info else None
            if vt:
                pass2_ids = [
                    str(r.id) for r in generated_items
                    if r and not getattr(r, "not_applicable", False)
                ]
                if pass2_ids:
                    try:
                        ac_svc = AcceptanceCriteriaService(self.db)
                        ac_generated, ac_failed = await ac_svc.generate_ac_for_assessment_ids(
                            assessment_ids=pass2_ids,
                            hara_study_id=hara_study_id,
                            vehicle_type=vt,
                        )
                        logger.info(f"[generate] AC pass 2 generated={ac_generated}, failed={ac_failed}")
                    except Exception as exc:
                        logger.error(f"AC pass 2 failed (non-fatal): {exc}")
            else:
                logger.warning("[AC] Pass 2 skipped — vehicle type not set")

        all_assessments = await self.repo.get_by_study(hara_study_id)

        logger.info(
            f"[generate] done generated={len(generated_items)}, "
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
        elif study_type == "iso12100":
            # Recompute PLr server-side from S/F/P (changed-or-existing). plr is
            # excluded from RiskAssessmentUpdate so it can never come from the client.
            s = changes.get("severity")                 or existing.severity
            f = changes.get("frequency")                or existing.frequency
            p = changes.get("possibility_of_avoidance") or existing.possibility_of_avoidance
            if s and f and p:
                changes["plr"] = compute_plr(s, f, p)
        else:
            if "safety_goal" in changes and changes.get("safety_goal") and not changes.get("safety_goal_id"):
                next_seq = await self.repo.get_next_safety_goal_sequence(existing.hara_study_id)
                changes["safety_goal_id"] = f"SG-{next_seq:03d}"
            changes = self._recompute_asil(changes, existing)

        # ── Change tracking ──
        log_entry = build_change_entry(existing, changes, "manual_edit", "manual_edit")
        if log_entry:
            await append_change_log(self.repo.collection, assessment_id, log_entry)

        updated = await self.repo.update_fields(assessment_id, changes)
        return self._to_response(updated)

    async def mark_changes_reviewed(self, assessment_id: str) -> RiskAssessmentResponse:
        """Mark the change_log as reviewed (clears highlights in the UI)"""
        existing = await self.repo.get_by_id(assessment_id)
        if not existing:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found"
            )
            
        updated = await self.repo.update_fields(
            assessment_id,
            {"change_log_reviewed_at": datetime.utcnow()}
        )
        return self._to_response(updated)

    async def delete(self, assessment_id: str) -> dict:
        if not await self.repo.delete(assessment_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
        return {"message": "Risk assessment deleted successfully"}