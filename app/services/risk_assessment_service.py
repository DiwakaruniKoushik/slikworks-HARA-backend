import asyncio
import json
import logging
from tokenize import group
from typing import List, Optional

from fastapi import HTTPException, status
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


def get_anthropic_client() -> AsyncAnthropic:
    if not settings.ANTHROPIC_API_KEY:
        raise ValueError("ANTHROPIC_API_KEY environment variable is not set")
    return AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)


# =============================================================================
# PROMPTS
# =============================================================================

# _SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer specialising in 
# Hazard Analysis and Risk Assessment (HARA). Your task is to analyse a hazard-scenario pair 
# and return a structured JSON object — nothing else, no markdown, no explanation.

# The exposure level and exposure rationale are already provided by the user — do NOT generate them.

# Output MUST be valid JSON matching this exact schema:
# {
#   "not_applicable": <true|false>,
#   "not_applicable_reason": "<one sentence explaining why this pair is not applicable, or null if applicable>",
#   "hazardous_event": "<concise description of what can happen to the driver, passengers or traffic participants if the hazard occurs, or null if not_applicable>",
#   "severity": "<S0|S1|S2|S3 or null if not_applicable>",
#   "severity_rationale": "<1-2 sentences justifying the severity level, or null if not_applicable>",
#   "controllability": "<C0|C1|C2|C3 or null if not_applicable>",
#   "controllability_rationale": "<1-2 sentences justifying the controllability level, or null if not_applicable>",
#   "safety_goal": "<The system shall ... safety goal statement, or null if not_applicable>",
#   "safe_state": "<description of the safe state to be reached, or null if not_applicable>"
# }

# Not Applicable Rules:
# - Set not_applicable=true ONLY when the hazard physically cannot manifest in this scenario,
#   or when occurrence would have zero consequence to any person under any circumstances.
# - Examples of genuinely not applicable: "loss of braking" in a "vehicle stationary, ignition off"
#   scenario; "unintended acceleration" in a "pedestrian-only zone at walking speed" scenario.
# - Do NOT use not_applicable for low-severity or low-probability cases — those must still be
#   assessed with S0/C0/QM. Low risk is still assessed risk.
# - When not_applicable=true: set all other fields to null except not_applicable_reason.
# - When not_applicable=false: not_applicable_reason must be null, all other fields must be populated.

# ISO 26262 scale reminders:
# Severity:        
# S0=no injuries, 
# S1=light-moderate (e.g. Bumps with roadside infrastructure, Pushing over roadside post, fence, etc., Light grazing damage, Damage entering/ exiting parking space, Leaving the road without collision or rollover), 
# S2=severe-life-threatening (e.g. Side impact with a narrow stationary object, e.g. passenger car crashing into a tree (impact to passenger cell) with very low speed, Rear/front collision with another passenger car with very low speed, Front collision (e.g. rear-ending another vehicle, semi-trailer, etc.) without passenger compartment deformation), 
# S3=life-threatening/fatal (e.g. Side impact with a narrow stationary object, e.g. passenger car crashing into a tree (impact to passenger cell) with medium speed, Rear/front collision with another vehicle with medium speed, Front collision (e.g. rear-ending another vehicle, semi-trailer, etc.) with passenger compartment deformation)

# Controllability: 
# C0=controllable (Controllable in general), 
# C1=simply controllable (More than 99% of the average drivers or other traffic participants are able to avoid harm), 
# C2=normally controllable (Between 90% and 99% of the average drivers or other traffic participants are able to avoid harm), 
# C3=difficult to control (Less than 90% of the average drivers or other traffic participants are able to avoid harm)

# When vehicle information is provided, use it to inform your severity rating:
# - A heavier or faster vehicle (e.g. heavy duty truck, high max speed) increases harm potential — lean toward higher severity.
# - Always justify how vehicle parameters influenced your severity rating in severity_rationale.

# When automation type is provided, use it to inform your controllability rating:
# - "Driver in car - non-autonomous": full driver authority, standard controllability reasoning applies.
# - "Driver in car - autonomous": driver may be out of the loop or have degraded situational awareness — lean toward C2 or C3 unless the scenario strongly justifies otherwise.
# - "Driver not in car - autonomous": no human override is possible — this strongly weighs toward C3 for most hazardous events. Only rate below C3 if the scenario provides a specific technical justification.
# - Always reference the automation type in controllability_rationale."""

_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer specialising in 
Hazard Analysis and Risk Assessment (HARA). Your task is to analyse a hazard-scenario pair 
and return a structured JSON object — nothing else, no markdown, no explanation.

The exposure level and exposure rationale are already provided by the user — do NOT generate them.

Output MUST be valid JSON matching this exact schema:
{
  "not_applicable": <true|false>,
  "not_applicable_reason": "<one sentence explaining why this pair is not applicable, or null if applicable>",
  "hazardous_event": "<concise description of what can happen to the driver, passengers or traffic participants if the hazard occurs, or null if not_applicable>",
  "severity": "<S0|S1|S2|S3 or null if not_applicable>",
  "severity_rationale": "<1-2 sentences justifying the severity level, or null if not_applicable>",
  "controllability": "<C0|C1|C2|C3 or null if not_applicable>",
  "controllability_rationale": "<1-2 sentences justifying the controllability level, or null if not_applicable>",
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

ISO 26262 Severity scale:
S0 = No injuries
S1 = Light to moderate injuries
S2 = Severe to life-threatening injuries (survival probable)
S3 = Life-threatening to fatal injuries (survival uncertain or unlikely)

Severity must be grounded in delta-velocity (closing speed between the vehicle and the struck
object/person). Use the following thresholds as your primary reference — always reason about
the likely delta-v given the scenario, the vehicle's max speed, and the specific hazardous event:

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

When the scenario does not involve a direct collision (e.g. loss of control with no impact,
driver startled but regains control), apply the S0–S3 descriptors directly without delta-v.

When vehicle information is provided, use it to inform your delta-v estimates:
- A heavier or faster vehicle (e.g. heavy duty truck, high max speed) increases closing speed
  and energy transfer — estimate a higher delta-v and lean toward higher severity.
- Always state in severity_rationale how the vehicle type and max speed influenced your
  delta-v estimate and severity rating.

In severity_rationale: state the collision type, estimate the likely delta-v range given the
scenario and vehicle parameters, cite the applicable threshold, and state the resulting severity.

Controllability:
C0 = Controllable in general
C1 = Simply controllable (>99% of average drivers/participants can avoid harm)
C2 = Normally controllable (90–99% of average drivers/participants can avoid harm)
C3 = Difficult to control (<90% of average drivers/participants can avoid harm)

When automation type is provided, use it to inform your controllability rating:
- "Driver in car - non-autonomous": full driver authority, standard controllability reasoning applies.
- "Driver in car - autonomous": driver may be out of the loop or have degraded situational awareness — lean toward C2 or C3 unless the scenario strongly justifies otherwise.
- "Driver not in car - autonomous": no human override is possible — this strongly weighs toward C3 for most hazardous events. Only rate below C3 if the scenario provides a specific technical justification.
- Always reference the automation type in controllability_rationale.

Safety Goal Rules:
- If the computed ASIL is QM: set safety_goal=null and safe_state=null.
- If ASIL is A, B, C, or D: generate a safety goal that:
  * Begins with "Prevent", "Avoid", or "Ensure"
  * Addresses the ROOT hazardous behaviour — write at the highest abstraction level
    that remains correct. Do not include scenario-specific details such as speed,
    road type, weather, or operating conditions in the goal statement.
  * Is solution-agnostic — do not reference sensors, ECUs, software, or any specific component
  * Is a single, clear, concise sentence
  * Aim for the broadest correct statement that still meaningfully captures the hazard —
    a goal that could apply across multiple operating scenarios for this hazard is preferred
    over one that is tightly bound to this specific scenario

Safe State Rules:
- If the computed ASIL is QM: set safe_state=null.
- If ASIL is A, B, C, or D: generate a safe state that:
  * Describes the condition of the vehicle in which there is no unreasonable risk
  * Is written at a high abstraction level — no scenario-specific details
  * Is solution-agnostic — no specific components or implementation mechanisms
  * Is a single, clear, concise sentence
  * Reflects a predictable and achievable vehicle response to mitigate the hazard"""

def _build_user_prompt(
    hazard_id: str,
    hazard_name: str,
    hazard_description: str,
    scenario_description: str,
    exposure: str,
    exposure_rationale: str,
    vehicle_info: dict,
    automation_type: str,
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
        if vehicle_info.get("max_steering_angle") is not None:
            lines.append(f"  Max Steering Angle: {vehicle_info['max_steering_angle']}°")
        if lines:
            vehicle_block = "\nVehicle Information:\n" + "\n".join(lines)

    automation_block = ""
    if automation_type:
        automation_block = f"\nVehicle Automation Type: {automation_type}"

    return f"""Hazard ID: {hazard_id}
Hazard Name: {hazard_name}
Hazard Description: {hazard_description or 'Not provided'}
Operating Scenario: {scenario_description}

User-provided Exposure Level: {exposure}
User-provided Exposure Rationale: {exposure_rationale}
{vehicle_block}{automation_block}

Perform the HARA assessment for this hazard-scenario pair."""


# =============================================================================
# DEDUP PROMPT
# =============================================================================

_DEDUP_SYSTEM_PROMPT = """You are an expert ISO 26262 functional safety engineer.
You are given a list of safety goals and their associated safe states generated for a HARA study.
Your task is to identify groups of goals that express the same or sufficiently similar safety
intent and consolidate them — the goal is to produce the minimum number of distinct safety goals
that are still technically correct and complete.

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
  even if the wording or scenario context differs slightly.
  The test is: would a single canonical goal reasonably and correctly cover all member pairs?
  If yes, merge.
- Do NOT merge goals that address fundamentally different hazardous behaviours.
  Examples that must never merge: "loss of steering control" with "unintended acceleration",
  or "unintended braking" with "door opening while moving".
- Every safety goal ID in the input must appear in exactly one group in the output.
- A group with one member means that goal is unique — still include it.

Output quality rules:
- canonical_goal must begin with "Prevent", "Avoid", or "Ensure"
- canonical_goal must address the root hazardous behaviour, not a specific scenario
- canonical_goal must be solution-agnostic — no sensors, ECUs, software, or specific components
- canonical_goal must be a single, clear, concise sentence at high abstraction level
- canonical_safe_state must describe the vehicle condition in which there is no unreasonable risk
- canonical_safe_state must be solution-agnostic and not reference specific scenarios
- canonical_safe_state must be a single, clear, concise sentence
- Pick or synthesise the best-worded statements from the group members for both fields"""


def _build_dedup_prompt(goals: list[dict]) -> str:
    lines = [f"Safety goals to deduplicate ({len(goals)} total):"]
    for g in goals:
        lines.append(f"  {g['safety_goal_id']}:")
        lines.append(f"    Goal:       {g['safety_goal']}")
        lines.append(f"    Safe State: {g.get('safe_state') or 'Not defined'}")
    lines.append("\nIdentify duplicate/overlapping goals and return merge groups with canonical goal and safe state.")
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

    # ── Serialisation helper ──────────────────────────────────────────────────

    def _to_response(self, assessment) -> RiskAssessmentResponse:
        data = assessment.model_dump(by_alias=True)
        if "_id" in data:
            data["id"] = str(data.pop("_id"))
        elif "id" in data and not isinstance(data["id"], str):
            data["id"] = str(data["id"])
        return RiskAssessmentResponse(**data)

    # ── ASIL recompute helper ─────────────────────────────────────────────────

    @staticmethod
    def _recompute_asil(changes: dict, existing) -> dict:
        e = changes.get("exposure")        or (existing.exposure        if existing else None)
        s = changes.get("severity")        or (existing.severity        if existing else None)
        c = changes.get("controllability") or (existing.controllability if existing else None)
        if e and s and c:
            changes["asil"] = compute_asil(e, s, c)
        return changes

    # ── Comment helpers ───────────────────────────────────────────────────────

    async def add_comment(
        self, assessment_id: str, data: AddRiskAssessmentCommentRequest
    ) -> RiskAssessmentResponse:
        existing = await self.repo.get_by_id(assessment_id)
        if not existing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
        comment = RiskAssessmentCommentInDB(
            user_id=data.user_id,
            user_name=data.user_name,
            text=data.text,
            parent_id=data.parent_id,
        )
        updated = await self.repo.add_comment(assessment_id, comment)
        return self._to_response(updated)

    async def update_comments(
        self, assessment_id: str, comments: list
    ) -> RiskAssessmentResponse:
        existing = await self.repo.get_by_id(assessment_id)
        if not existing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")
        serialized = [c.model_dump() if hasattr(c, "model_dump") else c for c in comments]
        updated = await self.repo.update_comments(assessment_id, serialized)
        return self._to_response(updated)

    # ── Pass 2: deduplication ─────────────────────────────────────────────────

    async def _deduplicate_safety_goals(self, hara_study_id: str) -> None:
        """
        Pass 2: fetch all generated goals, ask AI to identify duplicates,
        apply merge map, then renumber cleanly SG-001, SG-002, ...
        """

        def sg_sort_key(sg_id: str) -> int:
            try:
                return int(sg_id.split("-")[1])
            except (IndexError, ValueError):
                return 9999

        # ── 1. Fetch all distinct goals ───────────────────────────────────────
        goals = await self.repo.get_existing_safety_goals(hara_study_id)
        if len(goals) <= 1:
            if len(goals) == 1 and goals[0]["safety_goal_id"] != "SG-001":
                await self.repo.bulk_remap_safety_goals(
                    hara_study_id,
                    {goals[0]["safety_goal_id"]: {"new_id": "SG-001", "new_text": goals[0]["safety_goal"]}},
                )
            return

        # ── 2. Single AI call ─────────────────────────────────────────────────
        client = get_anthropic_client()
        prompt = _build_dedup_prompt(goals)

        try:
            message = await client.messages.create(
                model       = "claude-sonnet-4-20250514",
                max_tokens  = 2048,
                temperature = 0,
                system      = _DEDUP_SYSTEM_PROMPT,
                messages    = [{"role": "user", "content": prompt}],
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

        # ── 3. Build merge map ────────────────────────────────────────────────
        merge_remap: dict[str, dict] = {}

        for group in groups:
            member_ids           = group.get("member_ids", [])
            canonical_text       = group.get("canonical_goal", "")
            canonical_safe_state = group.get("canonical_safe_state")  # ← add
            if not member_ids:
                continue
            canonical_id = min(member_ids, key=sg_sort_key)
            for mid in member_ids:
                merge_remap[mid] = {
                    "new_id":         canonical_id,
                    "new_text":       canonical_text,
                    "new_safe_state": canonical_safe_state,  # ← add
                }

        if merge_remap:
            await self.repo.bulk_remap_safety_goals(hara_study_id, merge_remap)

        # ── 4. Renumber all distinct goal IDs cleanly ─────────────────────────
        goals_after        = await self.repo.get_existing_safety_goals(hara_study_id)
        goals_after_sorted = sorted(goals_after, key=lambda g: sg_sort_key(g["safety_goal_id"]))

        renumber_remap: dict[str, dict] = {}
        for i, g in enumerate(goals_after_sorted, start=1):
            new_id = f"SG-{i:03d}"
            if g["safety_goal_id"] != new_id:
                renumber_remap[g["safety_goal_id"]] = {
                    "new_id":         new_id,
                    "new_text":       g["safety_goal"],
                    "new_safe_state": g.get("safe_state"),  # ← add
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
    ) -> RiskAssessmentResponse:
        client = get_anthropic_client()
        prompt = _build_user_prompt(
            hazard_id, hazard_name, hazard_description,
            scenario_description, exposure, exposure_rationale,
            vehicle_info, automation_type,
        )

        message = await client.messages.create(
            model      = "claude-sonnet-4-20250514",
            max_tokens = 1024,
            system     = _SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": prompt}],
        )

        raw = message.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        ai_data = json.loads(raw)

        existing = await self.repo.get_by_hazard_scenario(hara_study_id, hazard_id, scenario_id)

        # ── Not applicable path ───────────────────────────────────────────────
        if ai_data.get("not_applicable"):
            logger.info(
                f"ℹ️ Pair {hazard_id}/{scenario_id} marked not applicable: "
                f"{ai_data.get('not_applicable_reason')}"
            )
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
            }
            if existing:
                updated = await self.repo.update_fields(str(existing.id), changes)
                return self._to_response(updated)
            else:
                create_data = RiskAssessmentCreate(
                    hara_study_id=hara_study_id,
                    hazard_id=hazard_id,
                    scenario_id=scenario_id,
                    **changes,
                )
                created = await self.repo.create(create_data)
                return self._to_response(created)

        # ── Normal assessment path ────────────────────────────────────────────
        s     = ai_data.get("severity")
        c     = ai_data.get("controllability")
        asil: Optional[ASILLevel] = compute_asil(exposure, s, c) if (s and c) else None
        sg_id = f"SG-{safety_goal_sequence:03d}"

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
            "safety_goal":               ai_data.get("safety_goal"),
            "safety_goal_id":            sg_id,
            "safe_state":                ai_data.get("safe_state"),
            "is_generated":              True,
        }

        if existing:
            updated = await self.repo.update_fields(str(existing.id), changes)
            return self._to_response(updated)
        else:
            create_data = RiskAssessmentCreate(
                hara_study_id=hara_study_id,
                hazard_id=hazard_id,
                scenario_id=scenario_id,
                **changes,
            )
            created = await self.repo.create(create_data)
            return self._to_response(created)

    # ── Generate all (two-pass) ───────────────────────────────────────────────

    async def generate_all(self, hara_study_id: str, force: bool = False) -> GenerateAllResponse:

        # ── 1. Load hazards ───────────────────────────────────────────────────
        hazard_docs = await self.hazards_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)
        print(f"🔍 Hazards found: {len(hazard_docs)}")

        if not hazard_docs:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No hazards found. Add hazards before generating risk assessments.",
            )

        # ── 2. Load mappings → hazard_id: [scenario_ids] ─────────────────────
        mapping_docs = await self.mappings_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)
        print(f"🔍 Mappings found: {len(mapping_docs)}")

        hazard_to_scenarios: dict[str, list[str]] = {}
        for m in mapping_docs:
            hid = m.get("hazard_id")
            for sid in m.get("operating_scenario_ids", []):
                hazard_to_scenarios.setdefault(hid, []).append(str(sid))
        print(f"🔍 hazard_to_scenarios: {hazard_to_scenarios}")

        # ── 3. Load scenarios ─────────────────────────────────────────────────
        scenario_docs = await self.scenarios_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)
        print(f"🔍 Scenarios found: {len(scenario_docs)}")
        scenario_map = {str(s["_id"]): s for s in scenario_docs}

        # ── 4. Load vehicle info ──────────────────────────────────────────────
        vehicle_info_doc = await self.studies_col.find_one({"hara_study_id": hara_study_id})
        vehicle_info     = vehicle_info_doc or {}
        automation_type  = vehicle_info.get("automation_type", "")

        # ── 5. Build task list ────────────────────────────────────────────────
        next_sg          = await self.repo.get_next_safety_goal_sequence(hara_study_id)
        sg_counter       = next_sg
        tasks            = []
        skipped          = 0
        missing_exposure = 0

        for hazard in hazard_docs:
            mongo_id     = str(hazard["_id"])
            scenario_ids = hazard_to_scenarios.get(mongo_id, [])
            hid          = hazard.get("hazard_id") or mongo_id
            print(f"🔍 Hazard mongo_id={mongo_id}, matched={len(scenario_ids)} scenarios")

            for sid in scenario_ids:
                scenario = scenario_map.get(sid)
                if not scenario:
                    continue

                existing = await self.repo.get_by_hazard_scenario(hara_study_id, hid, sid)

                # if existing and existing.is_generated:
                #     skipped += 1
                #     continue

                exposure           = scenario.get("exposure")
                exposure_rationale = scenario.get("exposure_rationale")
                print(f"🔍 Pair {hid}/{sid}: exposure={exposure}, existing={existing is not None}")

                if not exposure:
                    logger.warning(f"⚠️ Skipping {hid}/{sid} — exposure not set by user")
                    missing_exposure += 1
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
                ))
                sg_counter += 1

        print(f"🔍 Final — tasks={len(tasks)}, skipped={skipped}, missing_exposure={missing_exposure}")

        if not tasks:
            existing_all = await self.repo.get_by_study(hara_study_id)
            return GenerateAllResponse(
                generated=0,
                skipped=skipped,
                failed=0,
                missing_exposure=missing_exposure,
                results=[self._to_response(r) for r in existing_all],
            )

        # ── 6. Pass 1: parallel generation ───────────────────────────────────
        async def _safe_generate(args):
            try:
                return await self._generate_single(*args), None
            except Exception as exc:
                logger.error(f"❌ Generation failed for {args[1]}/{args[4]}: {exc}")
                print(f"❌ GENERATION ERROR: {exc}")
                import traceback
                traceback.print_exc()
                return None, str(exc)

        raw_results = await asyncio.gather(*[_safe_generate(t) for t in tasks])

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

        # ── 7. Pass 2: deduplicate and renumber safety goals ──────────────────
        # Only run if at least one applicable assessment was generated
        applicable_count = len(generated_items) - not_applicable_count
        if applicable_count > 0:
            try:
                await self._deduplicate_safety_goals(hara_study_id)
            except Exception as exc:
                logger.error(f"Safety goal deduplication failed (non-fatal): {exc}")

        # ── 8. Return final state ─────────────────────────────────────────────
        all_assessments = await self.repo.get_by_study(hara_study_id)

        print(
            f"🔍 Generation complete — generated={len(generated_items)}, "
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
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Risk assessment not found",
            )

        # Only include fields explicitly passed in the request — respects False and null
        changes = {
            k: v for k, v in data.model_dump().items()
            if k in data.model_fields_set
        }

        # Auto-assign SG ID when user creates a new goal with no existing ID
        if (
            "safety_goal" in changes
            and not changes.get("safety_goal_id")
            #and not (existing.safety_goal_id)
        ):
            next_seq = await self.repo.get_next_safety_goal_sequence(existing.hara_study_id)
            changes["safety_goal_id"] = f"SG-{next_seq:03d}"

        changes = self._recompute_asil(changes, existing)
        updated = await self.repo.update_fields(assessment_id, changes)
        return self._to_response(updated)

    async def delete(self, assessment_id: str) -> dict:
        if not await self.repo.delete(assessment_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Risk assessment not found",
            )
        return {"message": "Risk assessment deleted successfully"}