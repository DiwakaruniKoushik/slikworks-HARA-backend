import asyncio
import json
import logging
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
  "safety_goal": "<The system shall ... safety goal statement, or null if not_applicable>",
  "safe_state": "<description of the safe state to be reached, or null if not_applicable>"
}

Not Applicable Rules:
- Set not_applicable=true ONLY when the hazard physically cannot manifest in this scenario,
  or when occurrence would have zero consequence to any person under any circumstances.
- Examples of genuinely not applicable: "loss of braking" in a "vehicle stationary, ignition off"
  scenario; "unintended acceleration" in a "pedestrian-only zone at walking speed" scenario.
- Do NOT use not_applicable for low-severity or low-probability cases — those must still be
  assessed with S0/C0/QM. Low risk is still assessed risk.
- When not_applicable=true: set all other fields to null except not_applicable_reason.
- When not_applicable=false: not_applicable_reason must be null, all other fields must be populated.

ISO 26262 scale reminders:
Severity:        
S0=no injuries, 
S1=light-moderate (e.g. Bumps with roadside infrastructure, Pushing over roadside post, fence, etc., Light grazing damage, Damage entering/ exiting parking space, Leaving the road without collision or rollover), 
S2=severe-life-threatening (e.g. Side impact with a narrow stationary object, e.g. passenger car crashing into a tree (impact to passenger cell) with very low speed, Rear/front collision with another passenger car with very low speed, Front collision (e.g. rear-ending another vehicle, semi-trailer, etc.) without passenger compartment deformation), 
S3=life-threatening/fatal (e.g. Side impact with a narrow stationary object, e.g. passenger car crashing into a tree (impact to passenger cell) with medium speed, Rear/front collision with another vehicle with medium speed, Front collision (e.g. rear-ending another vehicle, semi-trailer, etc.) with passenger compartment deformation)

Controllability: 
C0=controllable (Controllable in general), 
C1=simply controllable (More than 99% of the average drivers or other traffic participants are able to avoid harm), 
C2=normally controllable (Between 90% and 99% of the average drivers or other traffic participants are able to avoid harm), 
C3=difficult to control (Less than 90% of the average drivers or other traffic participants are able to avoid harm)

When vehicle information is provided, use it to inform your severity rating:
- A heavier or faster vehicle (e.g. heavy duty truck, high max speed) increases harm potential — lean toward higher severity.
- Always justify how vehicle parameters influenced your severity rating in severity_rationale.

When automation type is provided, use it to inform your controllability rating:
- "Driver in car - non-autonomous": full driver authority, standard controllability reasoning applies.
- "Driver in car - autonomous": driver may be out of the loop or have degraded situational awareness — lean toward C2 or C3 unless the scenario strongly justifies otherwise.
- "Driver not in car - autonomous": no human override is possible — this strongly weighs toward C3 for most hazardous events. Only rate below C3 if the scenario provides a specific technical justification.
- Always reference the automation type in controllability_rationale."""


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
You are given a list of safety goals generated for a HARA study.
Your task is to identify groups of goals that express the same safety intent and consolidate them.

Return ONLY a valid JSON array — no markdown, no explanation, no preamble:
[
  {
    "member_ids": ["SG-001", "SG-003"],
    "canonical_goal": "<best-worded single goal statement that covers all members>"
  }
]

Rules:
- Every safety goal ID in the input must appear in exactly one group in the output
- A group with one member means that goal is unique — still include it
- canonical_goal must be a complete "The system shall..." statement
- Only merge goals that are genuinely the same safety intent — do not merge distinct hazards
- Pick or synthesise the best-worded statement from the group members as canonical_goal"""


def _build_dedup_prompt(goals: list[dict]) -> str:
    lines = [f"Safety goals to deduplicate ({len(goals)} total):"]
    for g in goals:
        lines.append(f"  {g['safety_goal_id']}: {g['safety_goal']}")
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
            member_ids     = group.get("member_ids", [])
            canonical_text = group.get("canonical_goal", "")
            if not member_ids:
                continue
            canonical_id = min(member_ids, key=sg_sort_key)
            for mid in member_ids:
                merge_remap[mid] = {
                    "new_id":   canonical_id,
                    "new_text": canonical_text,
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
                    "new_id":   new_id,
                    "new_text": g["safety_goal"],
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
                    scenario.get("description", ""),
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

        changes = {k: v for k, v in data.model_dump().items() if v is not None}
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