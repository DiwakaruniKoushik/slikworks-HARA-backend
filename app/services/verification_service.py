"""
HARA Verification Pipeline — runs after generation to enforce data integrity.

Stage 1 — Data Integrity:
    1. Deduplicate hazards (by user-facing `hazard_id`, e.g. "H-1")
    2. Deduplicate operating scenarios under each hazard (per-hazard, not study-wide)
    3. Deduplicate risk assessments by (hazard, scenario) pair
    4. Remove orphan assessments (hazard or scenario no longer exists)
    5. Fill blank `hazardous_event` with "No Hazardous Event" + rationale
       (a) Update existing rows whose hazardous_event is null/empty/whitespace/dash
       (b) Create rows for every (hazard, scenario) pair in the mappings that
           has no assessment yet

Stage 3 — Assumption Compliance:
    SAFETY: Stage 3 will NEVER auto-mark rows as not_applicable. If the LLM
    thinks a row is incompatible with an assumption, the patch is blocked and
    counted as `na_blocked`. The user sees a warning to review their assumptions
    and re-generate. This prevents nonsensical or overly broad assumptions from
    wiping all generated data.

ISO 26262 only. SOTIF flows do not call this endpoint.

IMPORTANT NOTE ON ID FORMATS — they are NOT the same across collections:
    HaraHazard._id                       = MongoDB ObjectId  (e.g. "69f1...")
    HaraHazard.hazard_id                 = user-facing ID    (e.g. "H-1")
    OperatingScenario._id                = MongoDB ObjectId
    OperatingScenario.operating_scenario_id = user-facing ID (e.g. "OS-1")
    HaraMapping.hazard_id                = hazard's MongoDB ObjectId (string)
    HaraMapping.operating_scenario_ids   = scenarios' MongoDB ObjectIds (strings)
    RiskAssessment.hazard_id             = hazard's user-facing ID  ← !
    RiskAssessment.scenario_id           = scenario's MongoDB ObjectId (string)

So mapping → assessment requires resolving the hazard mongo_id to the user-facing
hazard_id via the hazards collection.
"""

import asyncio
import logging
from collections import defaultdict
from datetime import datetime
from typing import Any,  Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import UpdateOne

from app.models.risk_assessment import compute_asil, compute_plr, clamp_iso12100_severity
from app.models.verification import (
    Stage1Details,
    Stage1VerifyResponse,
    Stage2Details,
    Stage2VerifyResponse,
    Stage3Details,
    Stage3VerifyResponse,
    Stage4Details,
    Stage4VerifyResponse,
)
from app.repos.risk_assessment_repo import RiskAssessmentRepository
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.text_quality import (
    check_assumption_violations,
    cluster_for_consistency,
    convert_imperial_to_metric,
    expand_abbreviations_in_text,
    grammar_fix_batch,
)
from app.utils.change_tracker import append_change_log
from app.services.acceptance_criteria_service import AcceptanceCriteriaService
from app.utils.webhook_helper import trigger_hara_update_webhook


logger = logging.getLogger(__name__)


NO_HAZARDOUS_EVENT_TEXT      = "No Hazardous Event"
# NO_HAZARDOUS_EVENT_RATIONALE = (
#     "No rationale — no hazardous event was identified for this hazard / operating scenario combination."
# )


class VerificationService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db               = db
        self.hazards_col      = db["hara_hazards"]
        self.scenarios_col    = db["hara_operating_scenarios"]
        self.mappings_col     = db["hara_mappings"]
        self.assessments_col  = db["hara_risk_assessments"]
        self.vehicle_info_col = db["hara_vehicle_info"]
        self.studies_col      = db["hara_studies"]
        self.repo             = RiskAssessmentRepository(db)
        self._ra_service      = RiskAssessmentService(db)
        self.ac_service       = AcceptanceCriteriaService(db)

    # ── Stage 1 entrypoint ────────────────────────────────────────────────────

    async def run_stage_1(self, hara_study_id: str) -> Stage1VerifyResponse:
        logger.info("Stage 1 verification starting for study=%s", hara_study_id)
        details = Stage1Details()

        details.duplicate_hazards_removed     = await self._dedupe_hazards(hara_study_id)
        details.duplicate_scenarios_removed   = await self._dedupe_scenarios_per_hazard(hara_study_id)
        details.duplicate_assessments_removed = await self._dedupe_assessments(hara_study_id)
        details.orphan_assessments_removed    = await self._remove_orphan_assessments(hara_study_id)
        details.blank_hazardous_events_filled = await self._fill_blank_hazardous_events(hara_study_id)

        total = (
            details.duplicate_hazards_removed
            + details.duplicate_scenarios_removed
            + details.duplicate_assessments_removed
            + details.orphan_assessments_removed
            + details.blank_hazardous_events_filled
        )

        fresh = await self.repo.get_by_study(hara_study_id)
        assessments = [self._ra_service._to_response(a) for a in fresh]

        logger.info(
            "Stage 1 done study=%s total=%d details=%s",
            hara_study_id, total, details.model_dump(),
        )

        return Stage1VerifyResponse(
            stage=1,
            name="Data Integrity",
            issues_found=total,
            issues_fixed=total,
            details=details,
            assessments=assessments,
        )

    # ── ID resolution helpers ─────────────────────────────────────────────────

    async def _load_hazard_lookups(self, hara_study_id: str) -> tuple[dict[str, str], list[dict]]:
        """
        Returns (mongo_id_to_user_id, raw_hazard_docs).
        mongo_id_to_user_id maps str(_id) → hazard_id (e.g. "H-1").
        """
        docs = await self.hazards_col.find(
            {"hara_study_id": hara_study_id}
        ).sort("created_at", 1).to_list(length=None)
        mongo_to_user = {
            str(d["_id"]): (d.get("hazard_id") or "")
            for d in docs
        }
        return mongo_to_user, docs

    # ── Sub-check 1: Deduplicate hazards by user-facing hazard_id ─────────────

    async def _dedupe_hazards(self, hara_study_id: str) -> int:
        docs = await self.hazards_col.find(
            {"hara_study_id": hara_study_id}
        ).sort("created_at", 1).to_list(length=None)

        groups: dict[str, list[dict]] = defaultdict(list)
        for d in docs:
            user_id = d.get("hazard_id") or ""
            if not user_id:
                continue
            groups[user_id].append(d)

        dup_mongo_ids: list[ObjectId] = []
        dup_mongo_id_strs: list[str] = []
        dup_user_ids_for_cleanup: set[str] = set()

        for user_id, items in groups.items():
            if len(items) <= 1:
                continue
            for dup in items[1:]:
                dup_mongo_ids.append(dup["_id"])
                dup_mongo_id_strs.append(str(dup["_id"]))
                dup_user_ids_for_cleanup.add(user_id)

        if not dup_mongo_ids:
            return 0

        result = await self.hazards_col.delete_many({"_id": {"$in": dup_mongo_ids}})

        await self.mappings_col.delete_many({
            "hara_study_id": hara_study_id,
            "hazard_id":     {"$in": dup_mongo_id_strs},
        })

        return result.deleted_count

    # ── Sub-check 2: Deduplicate scenarios per hazard ─────────────────────────

    async def _dedupe_scenarios_per_hazard(self, hara_study_id: str) -> int:
        mongo_to_user_hazard, _ = await self._load_hazard_lookups(hara_study_id)

        scenario_docs = await self.scenarios_col.find(
            {"hara_study_id": hara_study_id}
        ).sort("created_at", 1).to_list(length=None)
        os_user_id_by_oid: dict[str, str] = {
            str(s["_id"]): (s.get("operating_scenario_id") or "") for s in scenario_docs
        }
        os_created_at_by_oid: dict[str, datetime] = {
            str(s["_id"]): (s.get("created_at") or datetime.min) for s in scenario_docs
        }

        mappings = await self.mappings_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)

        total_removed = 0
        for mapping in mappings:
            hazard_mongo_id = mapping.get("hazard_id")
            hazard_user_id  = mongo_to_user_hazard.get(hazard_mongo_id or "")
            os_ids: list[str] = mapping.get("operating_scenario_ids") or []
            if len(os_ids) <= 1:
                continue

            buckets: dict[str, list[str]] = defaultdict(list)
            for sid in os_ids:
                user_id = os_user_id_by_oid.get(sid)
                if not user_id:
                    continue
                buckets[user_id].append(sid)

            duplicates_to_remove: list[str] = []
            for sids in buckets.values():
                if len(sids) <= 1:
                    continue
                sids_sorted = sorted(sids, key=lambda x: os_created_at_by_oid.get(x, datetime.min))
                duplicates_to_remove.extend(sids_sorted[1:])

            if not duplicates_to_remove:
                continue

            unset = {f"rationale_map.{sid}": "" for sid in duplicates_to_remove}
            await self.mappings_col.update_one(
                {"_id": mapping["_id"]},
                {
                    "$pull":  {"operating_scenario_ids": {"$in": duplicates_to_remove}},
                    "$unset": unset,
                    "$set":   {"updated_at": datetime.utcnow()},
                },
            )

            if hazard_user_id:
                await self.assessments_col.delete_many({
                    "hara_study_id": hara_study_id,
                    "hazard_id":     hazard_user_id,
                    "scenario_id":   {"$in": duplicates_to_remove},
                })

            total_removed += len(duplicates_to_remove)

        return total_removed

    # ── Sub-check 3: Deduplicate risk assessments by (hazard, scenario) pair ──

    async def _dedupe_assessments(self, hara_study_id: str) -> int:
        docs = await self.assessments_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)

        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for d in docs:
            key = (d.get("hazard_id") or "", d.get("scenario_id") or "")
            groups[key].append(d)

        ids_to_delete: list[ObjectId] = []
        for items in groups.values():
            if len(items) <= 1:
                continue
            items.sort(
                key=lambda x: (
                    1 if x.get("is_generated") else 0,
                    x.get("updated_at") or datetime.min,
                ),
                reverse=True,
            )
            for dup in items[1:]:
                ids_to_delete.append(dup["_id"])

        if not ids_to_delete:
            return 0
        result = await self.assessments_col.delete_many({"_id": {"$in": ids_to_delete}})
        return result.deleted_count

    # ── Sub-check 4: Remove orphan assessments ────────────────────────────────

    async def _remove_orphan_assessments(self, hara_study_id: str) -> int:
        mongo_to_user_hazard, _ = await self._load_hazard_lookups(hara_study_id)
        valid_hazard_user_ids = {v for v in mongo_to_user_hazard.values() if v}

        valid_scenario_mongo_ids: set[str] = set()
        async for d in self.scenarios_col.find(
            {"hara_study_id": hara_study_id}, {"_id": 1}
        ):
            valid_scenario_mongo_ids.add(str(d["_id"]))

        # ── SAFETY CHECK: count before deleting ──────────────────────────
        total_assessments = await self.assessments_col.count_documents(
            {"hara_study_id": hara_study_id}
        )
        if total_assessments == 0:
            return 0

        orphan_filter = {
            "hara_study_id": hara_study_id,
            "$or": [
                {"hazard_id":   {"$nin": list(valid_hazard_user_ids)}},
                {"scenario_id": {"$nin": list(valid_scenario_mongo_ids)}},
            ],
        }
        orphan_count = await self.assessments_col.count_documents(orphan_filter)

        # If ALL assessments would be deleted, something is wrong — abort
        if orphan_count == total_assessments and total_assessments > 0:
            logger.warning(
                "SAFETY: orphan sweep would delete ALL %d assessments for study=%s — "
                "aborting (likely ID format mismatch). valid_hazard_ids=%s, valid_scenario_ids=%d",
                total_assessments, hara_study_id,
                valid_hazard_user_ids, len(valid_scenario_mongo_ids),
            )
            return 0

        result = await self.assessments_col.delete_many(orphan_filter)
        return result.deleted_count

    # ── Sub-check 5: Fill blank hazardous events ──────────────────────────────

    async def _fill_blank_hazardous_events(self, hara_study_id: str) -> int:
        # (a) Update existing blank rows
        blank_match = {
            "hara_study_id": hara_study_id,
            "$and": [
                {"$or": [
                    {"hazardous_event": None},
                    {"hazardous_event": ""},
                    {"hazardous_event": {"$exists": False}},
                    {"hazardous_event": {"$regex": r"^[\s\-‐-―]*$"}},
                ]},
                {"$or": [
                    {"not_applicable": {"$ne": True}},
                    {"not_applicable": {"$exists": False}},
                ]},
            ],
        }
        update_result = await self.assessments_col.update_many(
            blank_match,
            {
                "$set": {
                    "hazardous_event":           NO_HAZARDOUS_EVENT_TEXT,
                    "updated_at":                datetime.utcnow(),
                },
            },
        )

        # (b) Create missing assessments
        mongo_to_user_hazard, _ = await self._load_hazard_lookups(hara_study_id)

        mappings = await self.mappings_col.find(
            {"hara_study_id": hara_study_id}
        ).to_list(length=None)

        expected_pairs: set[tuple[str, str]] = set()
        for m in mappings:
            hazard_mongo = m.get("hazard_id") or ""
            hazard_user  = mongo_to_user_hazard.get(hazard_mongo)
            if not hazard_user:
                continue
            for sid in (m.get("operating_scenario_ids") or []):
                expected_pairs.add((hazard_user, sid))

        existing_pairs: set[tuple[str, str]] = set()
        async for d in self.assessments_col.find(
            {"hara_study_id": hara_study_id},
            {"hazard_id": 1, "scenario_id": 1},
        ):
            existing_pairs.add((d.get("hazard_id") or "", d.get("scenario_id") or ""))

        missing_pairs = expected_pairs - existing_pairs
        if missing_pairs:
            now = datetime.utcnow()
            new_docs = [
                {
                    "hara_study_id":             hara_study_id,
                    "hazard_id":                 h,
                    "scenario_id":               s,
                    "hazardous_event":           NO_HAZARDOUS_EVENT_TEXT,
                    "is_generated":              False,
                    "comments":                  [],
                    "created_at":                now,
                    "updated_at":                now,
                }
                for (h, s) in missing_pairs
            ]
            await self.assessments_col.insert_many(new_docs)

        return update_result.modified_count + len(missing_pairs)

    # =========================================================================
    # STAGE 2 — TEXT QUALITY
    # =========================================================================

    _HAZARD_TEXT_FIELDS = ("description",)
    _SCENARIO_TEXT_FIELDS = ("scenario", "exposure_rationale")
    _ASSESSMENT_TEXT_FIELDS = (
        "hazardous_event",
        "severity_rationale",
        "controllability_rationale",
        "safety_goal",
        "safe_state",
        "not_applicable_reason",
    )
    _STAGE1_STUB_VALUES = {NO_HAZARDOUS_EVENT_TEXT}

    async def run_stage_2(self, hara_study_id: str) -> Stage2VerifyResponse:
        logger.info("Stage 2 verification starting for study=%s", hara_study_id)
        details = Stage2Details()

        hazard_docs    = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(None)
        scenario_docs  = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(None)
        assessment_docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)

        hazard_plans: dict[Any, dict[str, str]]     = defaultdict(dict)
        scenario_plans: dict[Any, dict[str, str]]   = defaultdict(dict)
        assessment_plans: dict[Any, dict[str, str]] = defaultdict(dict)

        for doc in hazard_docs:
            self._apply_text_quality_passes_ab(
                doc, self._HAZARD_TEXT_FIELDS, hazard_plans[doc["_id"]], details,
            )
        for doc in scenario_docs:
            self._apply_text_quality_passes_ab(
                doc, self._SCENARIO_TEXT_FIELDS, scenario_plans[doc["_id"]], details,
            )
        for doc in assessment_docs:
            if self._is_stage1_stub(doc):
                continue
            self._apply_text_quality_passes_ab(
                doc, self._ASSESSMENT_TEXT_FIELDS, assessment_plans[doc["_id"]], details,
            )

        grammar_tasks = []
        grammar_targets: list[tuple[str, Any, dict]] = []

        for doc in hazard_docs:
            current = {f: hazard_plans[doc["_id"]].get(f, doc.get(f)) for f in self._HAZARD_TEXT_FIELDS}
            grammar_tasks.append(grammar_fix_batch(current))
            grammar_targets.append(("hazard", doc["_id"], current))

        for doc in scenario_docs:
            current = {f: scenario_plans[doc["_id"]].get(f, doc.get(f)) for f in self._SCENARIO_TEXT_FIELDS}
            grammar_tasks.append(grammar_fix_batch(current))
            grammar_targets.append(("scenario", doc["_id"], current))

        for doc in assessment_docs:
            if self._is_stage1_stub(doc):
                continue
            current = {f: assessment_plans[doc["_id"]].get(f, doc.get(f)) for f in self._ASSESSMENT_TEXT_FIELDS}
            grammar_tasks.append(grammar_fix_batch(current))
            grammar_targets.append(("assessment", doc["_id"], current))

        grammar_results: list[dict[str, str]] = await asyncio.gather(*grammar_tasks, return_exceptions=False)

        for (kind, _id, _), corrections in zip(grammar_targets, grammar_results):
            if not corrections:
                continue
            details.grammar_fixes += len(corrections)
            plan = {
                "hazard":     hazard_plans,
                "scenario":   scenario_plans,
                "assessment": assessment_plans,
            }[kind][_id]
            for field, fixed in corrections.items():
                plan[field] = fixed

        await self._persist_stage_2_plans(
            hara_study_id, hazard_plans, scenario_plans, assessment_plans, assessment_docs,
        )

        details.fields_modified = (
            sum(len(p) for p in hazard_plans.values())
            + sum(len(p) for p in scenario_plans.values())
            + sum(len(p) for p in assessment_plans.values())
        )

        total = details.fields_modified
        fresh = await self.repo.get_by_study(hara_study_id)
        assessments = [self._ra_service._to_response(a) for a in fresh]

        logger.info("Stage 2 done study=%s fields_modified=%d", hara_study_id, total)

        return Stage2VerifyResponse(
            stage=2,
            name="Text Quality",
            issues_found=total,
            issues_fixed=total,
            details=details,
            assessments=assessments,
        )

    def _is_stage1_stub(self, doc: dict) -> bool:
        he = doc.get("hazardous_event")
        return he in self._STAGE1_STUB_VALUES

    def _apply_text_quality_passes_ab(
        self,
        doc: dict,
        fields: tuple[str, ...],
        plan: dict[str, str],
        details: Stage2Details,
    ) -> None:
        already_expanded: set[str] = set()
        for field in fields:
            original = doc.get(field) or ""
            if not original.strip():
                continue
            current = original

            current, expanded = expand_abbreviations_in_text(current, already_expanded)
            if expanded:
                details.abbreviations_expanded += len(expanded)

            current, conv_count = convert_imperial_to_metric(current)
            if conv_count:
                details.units_converted += conv_count

            if current != original:
                plan[field] = current

    async def _persist_stage_2_plans(
        self,
        hara_study_id: str,
        hazard_plans: dict[Any, dict[str, str]],
        scenario_plans: dict[Any, dict[str, str]],
        assessment_plans: dict[Any, dict[str, str]],
        assessment_docs: list[dict],
    ) -> None:
        now = datetime.utcnow()

        hazard_ops = [
            UpdateOne({"_id": _id}, {"$set": {**plan, "updated_at": now}})
            for _id, plan in hazard_plans.items() if plan
        ]
        scenario_ops = [
            UpdateOne({"_id": _id}, {"$set": {**plan, "updated_at": now}})
            for _id, plan in scenario_plans.items() if plan
        ]
        assessment_ops = [
            UpdateOne({"_id": _id}, {"$set": {**plan, "updated_at": now}})
            for _id, plan in assessment_plans.items() if plan
        ]

        if hazard_ops:
            await self.hazards_col.bulk_write(hazard_ops, ordered=False)
        if scenario_ops:
            await self.scenarios_col.bulk_write(scenario_ops, ordered=False)
        if assessment_ops:
            await self.assessments_col.bulk_write(assessment_ops, ordered=False)

        existing_by_id = {d["_id"]: d for d in assessment_docs}
        for _id, plan in assessment_plans.items():
            if not plan:
                continue
            existing = existing_by_id.get(_id, {})
            field_changes = [
                {"field": f, "from": _truncate_log(existing.get(f)), "to": _truncate_log(v)}
                for f, v in plan.items()
            ]
            entry = {
                "id":        str(ObjectId()),
                "timestamp": now,
                "user":      "system:verify_stage_2",
                "trigger":   "verify_stage_2",
                "changes":   field_changes,
            }
            await append_change_log(self.assessments_col, str(_id), entry)

    # =========================================================================
    # SOTIF HELPERS
    # =========================================================================
    async def _get_study_type(self, hara_study_id: str)-> str:
        """Returns 'sotif' or 'iso26262'. Defaults to 'iso26262' if missing."""
        doc = await self.studies_col.find_one(
            {"_id": ObjectId(hara_study_id)},
            {"study_type": 1},
        )
        
        return (doc or {}).get("study_type", "iso26262")
    
    def _compute_unreasonable_risk(self, severity: str | None, controllability: str | None ) -> bool:
        """
        Absence of unreasonable risk is established if S = S0 OR C = C0.
        In all other cases the hazardous event is unreasonable.
        """
        if not severity or not controllability:
            return False
        return severity != "S0" and controllability != "C0"
    
    async def _count_missing_crash_types(self, hara_study_id: str) -> int:
        """SOTIF Stage 3: count applicable, non-stub assessments missing crash_type."""
        count = await self.assessments_col.count_documents({
            "hara_study_id":   hara_study_id,
            "not_applicable":  {"$ne": True},
            "hazardous_event": {"$nin": [None, "", NO_HAZARDOUS_EVENT_TEXT]},
            "$or": [
                {"crash_type": {"$exists": False}},
                {"crash_type": None},
                {"crash_type": ""},
            ],
        })
        return count
        
    async def _detect_sotif_crash_type_mismatches(
    self,
    hara_study_id: str,
    details: Stage4Details,
    ) -> None:
        """
        SOTIF Stage 4: For each eligible assessment, ask LLM to predict crash_type
        from hazardous_event. Compare to stored value:
            - mismatch + crash_type_ai_suggested=True  → auto-correct via cascade
            - mismatch + crash_type_ai_suggested=False → flag only
        """
        # Verify SOTIF + load vehicle type for the cascade
        try:
            await self.ac_service._validate_sotif(hara_study_id)
        except Exception as exc:
            logger.warning("Stage 4 SOTIF check skipped (not SOTIF): %s", exc)
            return

        vehicle_type = await self.ac_service._get_vehicle_type(hara_study_id)
        if not vehicle_type:
            logger.warning("Stage 4 SOTIF check skipped — no vehicle_type configured")
            return

        # Get Claude client (raises if API key missing)
        try:
            client = self.ac_service._get_client()
        except Exception as exc:
            logger.warning("Stage 4 SOTIF check skipped — Claude client unavailable: %s", exc)
            return

        # Load eligible assessments
        docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)
        eligible = [
            a for a in docs
            if not self._is_stage1_stub(a)
            and not a.get("not_applicable")
            and (a.get("hazardous_event") or "").strip()
            and a.get("crash_type")  # must have current crash_type to detect a mismatch
        ]
        if not eligible:
            return

        # Run LLM suggestions in parallel
        async def _suggest(a: dict) -> tuple[dict, str | None]:
            try:
                sugg = await self.ac_service._suggest_crash_type(client, a)
                return a, sugg
            except Exception as exc:
                logger.error("Stage 4: crash_type suggestion failed for %s: %s", a["_id"], exc)
                return a, None

        results = await asyncio.gather(*[_suggest(a) for a in eligible])

        # Process mismatches
        now = datetime.utcnow()
        for a, suggested in results:
            if not suggested:
                continue
            current = a.get("crash_type")
            if suggested == current:
                continue
            
            ai_suggested = a.get("crash_type_ai_suggested") is True
    
            if ai_suggested:
                # Auto-correct via the AC service cascade (recomputes B, AH, T)
                try:
                    await self.ac_service.update_crash_type(
                        assessment_id = str(a["_id"]),
                        hara_study_id = hara_study_id,
                        crash_type    = suggested,
                        log_user      = "system:verify_stage_4",
                        log_trigger   = "verify_stage_4",
                    )
                    details.crash_type_mismatches_corrected += 1
                    logger.info(
                        "Stage 4: auto-corrected crash_type for %s: %s → %s",
                        a["_id"], current, suggested,
                    )
                except Exception as exc:
                    logger.error(
                        "Stage 4: failed to auto-correct crash_type for %s: %s",
                        a["_id"], exc,
                    )
            else:
                # Engineer set this manually — flag only
                details.crash_type_mismatches_flagged += 1
                change_entry = {
                    "id":        str(ObjectId()),
                    "timestamp": now,
                    "user":      "system:verify_stage_4",
                    "trigger":   "verify_stage_4",
                    "changes":   [],
                    "note":      (
                        f"Crash type mismatch flagged: stored '{current}', "
                        f"LLM suggested '{suggested}'. Engineer set manually — not auto-corrected."
                    ),
                }
                await append_change_log(self.assessments_col, str(a["_id"]), change_entry)
                logger.info(
                    "Stage 4: flagged crash_type mismatch for %s: stored=%s, suggested=%s",
                    a["_id"], current, suggested,
                )
    
    # =========================================================================
    # STAGE 3 — ASSUMPTION COMPLIANCE
    #
    # SAFETY: This stage will NEVER auto-mark rows as not_applicable.
    # If the LLM thinks a row is incompatible with an assumption, the entire
    # patch for that row is blocked. The count of blocked rows is returned as
    # `na_blocked` so the frontend can warn the user to review their
    # assumptions. This prevents nonsensical assumptions from wiping data.
    # =========================================================================

    _STAGE3_ALLOWED_FIELDS = {
        "severity",
        "severity_rationale",
        "controllability",
        "controllability_rationale",
        "hazardous_event",
        "hazardous_event_rationale",
        "not_applicable",
        "not_applicable_reason",
    }
    _STAGE3_VALID_SEVERITY        = {"S0", "S1", "S2", "S3"}
    _STAGE3_VALID_CONTROLLABILITY = {"C0", "C1", "C2", "C3"}
    _SEVERITY_RANK        = {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
    _CONTROLLABILITY_RANK = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}

    async def run_stage_3(self, hara_study_id: str) -> Stage3VerifyResponse:
        """
        Stage 3 — Assumption Compliance + (SOTIF) missing crash_type sweep.

        For both study types: LLM assumption sweep when assumptions are configured.
        For SOTIF: even when no assumptions, run the missing crash_type completeness sweep.
        """
        logger.info("Stage 3 verification starting for study=%s", hara_study_id)
        details = Stage3Details()

        study_type  = await self._get_study_type(hara_study_id)
        is_sotif    = study_type == "sotif"
        is_iso12100 = study_type == "iso12100"

        # ── Load assumptions ─────────────────────────────────────────────────
        # ISO 12100 assumptions live in hara_machine_info; ISO 26262 / SOTIF in
        # hara_vehicle_info. Both store a flat list under `assumptions`.
        if is_iso12100:
            vehicle_info_doc = await self.db["hara_machine_info"].find_one(
                {"hara_study_id": hara_study_id}
            )
        else:
            vehicle_info_doc = await self.vehicle_info_col.find_one(
                {"hara_study_id": hara_study_id}
            )
        raw_assumptions = (vehicle_info_doc or {}).get("assumptions") or []
        assumptions: list[str] = [
            (a.get("description") or "").strip()
            for a in raw_assumptions
            if isinstance(a, dict) and (a.get("description") or "").strip()
        ]
        assumption_objects: list[dict] = [
            a for a in raw_assumptions
            if isinstance(a, dict) and (a.get("description") or "").strip()
        ]
        details.assumptions_loaded = len(assumptions)

        # ── Block A: LLM assumption sweep ────────────────────────────────────
        if not assumptions:
            details.skipped_no_assumptions = True
            logger.info("Stage 3 LLM sweep skipped — no assumptions configured")
        else:
            await self._run_stage3_assumption_sweep(
                hara_study_id, assumptions, assumption_objects, details, is_sotif, is_iso12100,
            )

        # ── Block B: SOTIF crash_type completeness (always runs for SOTIF) ───
        if is_sotif:
            details.missing_crash_types = await self._count_missing_crash_types(hara_study_id)

        # ── Final response ───────────────────────────────────────────────────
        fresh = await self.repo.get_by_study(hara_study_id)
        assessments_out = [self._ra_service._to_response(a) for a in fresh]

        issues_found = (
            details.violations_detected
            + details.na_blocked
            + details.missing_crash_types
        )

        logger.info(
            "Stage 3 done study=%s type=%s violations=%d fields=%d derived=%d na_blocked=%d missing_ct=%d",
            hara_study_id, study_type,
            details.violations_detected,
            details.fields_corrected,
            details.asils_recomputed if not is_sotif else details.unreasonable_risks_recomputed,
            details.na_blocked,
            details.missing_crash_types,
        )

        return Stage3VerifyResponse(
            stage=3,
            name="Assumption Compliance",
            issues_found=issues_found,
            issues_fixed=details.fields_corrected,
            details=details,
            assessments=assessments_out,
        )

    async def _run_stage3_assumption_sweep(
        self,
        hara_study_id: str,
        assumptions: list[str],
        assumption_objects: list[dict],
        details: Stage3Details,
        is_sotif: bool,
        is_iso12100: bool = False,
    ) -> None:
        """Core LLM assumption sweep — shared between ISO 26262 and SOTIF."""
        hazard_docs     = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(None)
        scenario_docs   = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(None)
        assessment_docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)

        hazard_by_user_id = {h.get("hazard_id"): h for h in hazard_docs if h.get("hazard_id")}
        scenario_by_id    = {str(s["_id"]): s for s in scenario_docs}

        hazard_buckets: dict[str, list[dict]] = defaultdict(list)
        for a in assessment_docs:
            if self._is_stage1_stub(a) or a.get("not_applicable") is True:
                continue
            hid = a.get("hazard_id")
            if not hid:
                continue
            hazard_buckets[hid].append(a)

        tasks = []
        bucket_ids: list[str] = []
        for hid, rows in hazard_buckets.items():
            hazard = hazard_by_user_id.get(hid) or {}
            payload_rows = [
                self._build_stage3_row(a, hazard, scenario_by_id.get(a.get("scenario_id") or ""))
                for a in rows
            ]
            tasks.append(check_assumption_violations(assumptions, payload_rows))
            bucket_ids.append(hid)

        if not tasks:
            return

        results = await asyncio.gather(*tasks, return_exceptions=False)

        assessments_by_id = {str(a["_id"]): a for a in assessment_docs}
        ops: list[UpdateOne] = []
        now = datetime.utcnow()
        na_blocked = 0
        na_blocked_reasons: list[str] = []
        flagged_assumption_ids: set[str] = set()

        for hid, patches in zip(bucket_ids, results):
            if not patches:
                continue
            for aid, raw_patch in patches.items():
                existing = assessments_by_id.get(aid)
                if not existing:
                    continue
                sanitized = self._sanitize_stage3_patch(raw_patch, existing)
                if not sanitized:
                    continue

                # Block N/A patches
                if sanitized.get("not_applicable") is True:
                    na_blocked += 1
                    reason = (
                        raw_patch.get("not_applicable_reason")
                        or raw_patch.get("violation_summary")
                        or "No reason provided"
                    )
                    na_blocked_reasons.append(reason)
                    violated_indices = raw_patch.get("violated_assumption_indices") or []
                    for idx in violated_indices:
                        if isinstance(idx, int) and 1 <= idx <= len(assumption_objects):
                            a_id = assumption_objects[idx - 1].get("assumption_id")
                            if a_id:
                                flagged_assumption_ids.add(a_id)
                    continue

                # ISO 12100 uses a 2-level severity scale — clamp any S0/S3 the
                # LLM suggested onto S1/S2 before it is written.
                if is_iso12100 and "severity" in sanitized:
                    clamped = clamp_iso12100_severity(sanitized["severity"])
                    if clamped:
                        sanitized["severity"] = clamped
                    else:
                        sanitized.pop("severity", None)
                    if not sanitized:
                        continue

                # Recompute derived risk field (ASIL vs unreasonable_risk)
                new_sev = sanitized.get("severity",        existing.get("severity"))
                new_ctl = sanitized.get("controllability", existing.get("controllability"))
                exposure = existing.get("exposure")

                if "severity" in sanitized or "controllability" in sanitized or "possibility_of_avoidance" in sanitized:
                    if is_sotif:
                        if new_sev and new_ctl:
                            new_unr = self._compute_unreasonable_risk(new_sev, new_ctl)
                            if new_unr != existing.get("unreasonable_risk"):
                                sanitized["unreasonable_risk"] = new_unr
                                details.unreasonable_risks_recomputed += 1
                                if not new_unr and existing.get("safety_goal"):
                                    sanitized["safety_goal"]    = None
                                    sanitized["safety_goal_id"] = None
                                    sanitized["safe_state"]     = None
                    elif is_iso12100:
                        # ISO 12100: re-derive PLr from S × F × P. Frequency comes from the
                        # task input (not assumption-driven); severity/possibility may shift.
                        new_poss = sanitized.get("possibility_of_avoidance", existing.get("possibility_of_avoidance"))
                        freq     = existing.get("frequency")
                        if new_sev and freq and new_poss:
                            new_plr = compute_plr(new_sev, freq, new_poss)
                            if new_plr != existing.get("plr"):
                                sanitized["plr"] = new_plr
                                details.plrs_recomputed += 1
                    else:
                        if new_sev and new_ctl and exposure:
                            new_asil = compute_asil(exposure, new_sev, new_ctl)
                            if new_asil != existing.get("asil"):
                                sanitized["asil"] = new_asil
                                details.asils_recomputed += 1
                                if new_asil == "QM" and existing.get("safety_goal"):
                                    sanitized["safety_goal"]    = None
                                    sanitized["safety_goal_id"] = None
                                    sanitized["safe_state"]     = None

                details.violations_detected += 1
                details.fields_corrected    += sum(
                    1 for k in sanitized
                    if k not in ("asil", "unreasonable_risk", "plr", "safety_goal_id")
                )

                sanitized["updated_at"] = now
                ops.append(UpdateOne({"_id": existing["_id"]}, {"$set": sanitized}))

                change_entry = {
                    "id":        str(ObjectId()),
                    "timestamp": now,
                    "user":      "system:verify_stage_3",
                    "trigger":   "verify_stage_3",
                    "changes":   [
                        {"field": k, "from": _truncate_log(existing.get(k)), "to": _truncate_log(v)}
                        for k, v in sanitized.items()
                        if k not in ("updated_at",)
                    ],
                    "note":      raw_patch.get("violation_summary"),
                }
                await append_change_log(self.assessments_col, str(existing["_id"]), change_entry)

        if ops:
            await self.assessments_col.bulk_write(ops, ordered=False)

        details.rows_marked_na = 0
        details.na_blocked = na_blocked
        details.na_blocked_reasons = na_blocked_reasons
        details.flagged_assumption_ids = sorted(flagged_assumption_ids)

    def _build_stage3_row(self, a: dict, hazard: dict, scenario: dict | None) -> dict:
        return {
            "id":                        str(a["_id"]),
            "hazard_id":                 a.get("hazard_id"),
            "hazard_name":               hazard.get("name"),
            "hazard_description":        hazard.get("description"),
            "scenario_description":      (scenario or {}).get("scenario"),
            "exposure":                  a.get("exposure")           or (scenario or {}).get("exposure"),
            "exposure_rationale":        a.get("exposure_rationale") or (scenario or {}).get("exposure_rationale"),
            "hazardous_event":           a.get("hazardous_event"),
            "severity":                  a.get("severity"),
            "severity_rationale":        a.get("severity_rationale"),
            "controllability":           a.get("controllability"),
            "controllability_rationale": a.get("controllability_rationale"),
            "safety_goal":               a.get("safety_goal"),
            "safe_state":                a.get("safe_state"),
            "asil":                      a.get("asil"),
        }

    def _sanitize_stage3_patch(self, patch: dict, existing: dict) -> dict:
        out: dict[str, object] = {}
        for key, val in patch.items():
            if key == "violation_summary":
                continue
            if key not in self._STAGE3_ALLOWED_FIELDS:
                continue

            if key == "severity":
                if val not in self._STAGE3_VALID_SEVERITY:
                    continue
                if val == existing.get("severity"):
                    continue
                out[key] = val
            elif key == "controllability":
                if val not in self._STAGE3_VALID_CONTROLLABILITY:
                    continue
                if val == existing.get("controllability"):
                    continue
                out[key] = val
            elif key == "not_applicable":
                if val is True:
                    out[key] = True
            else:
                if isinstance(val, str) and val.strip():
                    out[key] = val.strip()

        return out

    # =========================================================================
    # STAGE 4 — SCORE CONSISTENCY
    # =========================================================================

    _SEVERITY_ORDER        = ["S0", "S1", "S2", "S3"]
    _CONTROLLABILITY_ORDER = ["C0", "C1", "C2", "C3"]

    async def run_stage_4(self, hara_study_id: str) -> Stage4VerifyResponse:
        """
        Stage 4 — Score Consistency + (SOTIF) crash type mismatch detection.

        For both study types: S/C clustering and median normalization.
        For SOTIF: derives unreasonable_risk instead of ASIL after score changes,
        then runs LLM crash type mismatch detection.
        """
        logger.info("Stage 4 verification starting for study=%s", hara_study_id)
        details = Stage4Details()

        study_type  = await self._get_study_type(hara_study_id)
        is_sotif    = study_type == "sotif"
        is_iso12100 = study_type == "iso12100"

        hazard_docs     = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(None)
        scenario_docs   = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(None)
        assessment_docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)

        hazard_by_user_id = {h.get("hazard_id"): h for h in hazard_docs if h.get("hazard_id")}
        scenario_by_id    = {str(s["_id"]): s for s in scenario_docs}

        eligible: list[dict] = []
        eligible_by_id: dict[str, dict] = {}
        for a in assessment_docs:
            if self._is_stage1_stub(a) or a.get("not_applicable") is True:
                continue
            aid = str(a["_id"])
            eligible_by_id[aid] = a
            eligible.append(self._build_stage4_row(aid, a, hazard_by_user_id, scenario_by_id))

        if len(eligible) < 2:
            # Even with too few rows for clustering, SOTIF still runs crash type check
            if is_sotif:
                await self._detect_sotif_crash_type_mismatches(hara_study_id, details)

            fresh = await self.repo.get_by_study(hara_study_id)
            return Stage4VerifyResponse(
                stage=4, name="Score Consistency",
                issues_found=details.crash_type_mismatches_corrected + details.crash_type_mismatches_flagged,
                issues_fixed=details.crash_type_mismatches_corrected,
                details=details,
                assessments=[self._ra_service._to_response(a) for a in fresh],
            )

        clusters = await cluster_for_consistency(eligible)
        sev_clusters = clusters.get("severity_clusters", [])
        ctl_clusters = clusters.get("controllability_clusters", [])
        details.severity_clusters        = len(sev_clusters)
        details.controllability_clusters = len(ctl_clusters)

        patches: dict[str, dict[str, object]] = defaultdict(dict)

        for cluster in sev_clusters:
            self._apply_median_to_cluster(
                cluster, "severity", self._SEVERITY_ORDER, eligible_by_id, patches,
            )
        # ISO 12100 has no controllability axis — skip controllability clustering.
        # (Possibility/frequency consistency clustering is a deferred follow-up; PLr
        # is still re-derived below whenever severity normalization changes a row.)
        for cluster in (ctl_clusters if not is_iso12100 else []):
            self._apply_median_to_cluster(
                cluster, "controllability", self._CONTROLLABILITY_ORDER, eligible_by_id, patches,
            )

        # Recompute derived risk field (ASIL vs unreasonable_risk)
        for aid, patch in patches.items():
            existing = eligible_by_id[aid]
            new_sev = patch.get("severity",        existing.get("severity"))
            new_ctl = patch.get("controllability", existing.get("controllability"))
            exposure = existing.get("exposure")

            if "severity" in patch or "controllability" in patch:
                if is_sotif:
                    if new_sev and new_ctl:
                        new_unr = self._compute_unreasonable_risk(new_sev, new_ctl)
                        if new_unr != existing.get("unreasonable_risk"):
                            patch["unreasonable_risk"] = new_unr
                            details.unreasonable_risks_recomputed += 1
                            if not new_unr and existing.get("safety_goal"):
                                patch["safety_goal"]    = None
                                patch["safety_goal_id"] = None
                                patch["safe_state"]     = None
                elif is_iso12100:
                    # ISO 12100: clamp the normalized severity onto the 2-level
                    # scale (S1/S2), then re-derive PLr. Frequency and possibility
                    # come from the existing row (not clustered in v1).
                    sev = clamp_iso12100_severity(new_sev)
                    if sev and "severity" in patch and patch["severity"] != sev:
                        patch["severity"] = sev
                    new_poss = existing.get("possibility_of_avoidance")
                    freq     = existing.get("frequency")
                    if sev and freq and new_poss:
                        new_plr = compute_plr(sev, freq, new_poss)
                        if new_plr != existing.get("plr"):
                            patch["plr"] = new_plr
                            details.plrs_recomputed += 1
                else:
                    if new_sev and new_ctl and exposure:
                        new_asil = compute_asil(exposure, new_sev, new_ctl)
                        if new_asil != existing.get("asil"):
                            patch["asil"] = new_asil
                            details.asils_recomputed += 1
                            if new_asil == "QM" and existing.get("safety_goal"):
                                patch["safety_goal"]    = None
                                patch["safety_goal_id"] = None
                                patch["safe_state"]     = None

        now = datetime.utcnow()
        ops = []
        for aid, patch in patches.items():
            if "severity" in patch:
                details.severity_corrections += 1
            if "controllability" in patch:
                details.controllability_corrections += 1

            patch_with_ts = {**patch, "updated_at": now}
            ops.append(UpdateOne({"_id": eligible_by_id[aid]["_id"]}, {"$set": patch_with_ts}))

            existing = eligible_by_id[aid]
            change_entry = {
                "id":        str(ObjectId()),
                "timestamp": now,
                "user":      "system:verify_stage_4",
                "trigger":   "verify_stage_4",
                "changes":   [
                    {"field": k, "from": _truncate_log(existing.get(k)), "to": _truncate_log(v)}
                    for k, v in patch.items()
                ],
            }
            await append_change_log(self.assessments_col, aid, change_entry)

        if ops:
            await self.assessments_col.bulk_write(ops, ordered=False)

        details.rows_with_changes = len(patches)

        # SOTIF crash type mismatch detection (runs after clustering)
        if is_sotif:
            await self._detect_sotif_crash_type_mismatches(hara_study_id, details)

        fresh = await self.repo.get_by_study(hara_study_id)
        assessments_out = [self._ra_service._to_response(a) for a in fresh]

        issues_found = (
            details.rows_with_changes
            + details.crash_type_mismatches_corrected
            + details.crash_type_mismatches_flagged
        )
        issues_fixed = (
            details.severity_corrections
            + details.controllability_corrections
            + details.crash_type_mismatches_corrected
        )

        logger.info(
            "Stage 4 done study=%s type=%s sev=%d ctl=%d derived=%d rows=%d ct_corrected=%d ct_flagged=%d",
            hara_study_id, study_type,
            details.severity_corrections,
            details.controllability_corrections,
            details.asils_recomputed if not is_sotif else details.unreasonable_risks_recomputed,
            details.rows_with_changes,
            details.crash_type_mismatches_corrected,
            details.crash_type_mismatches_flagged,
        )

        return Stage4VerifyResponse(
            stage=4,
            name="Score Consistency",
            issues_found=issues_found,
            issues_fixed=issues_fixed,
            details=details,
            assessments=assessments_out,
        )
        
    # =========================================================================
# ORCHESTRATOR — runs all 4 stages and persists verify state
#
# Internal method, no HTTP endpoint. Frontend keeps using the 4 per-stage
# endpoints for live progress. This method is for future integration with
# generate_all_risk_assessments, where verify runs as part of generation.
# =========================================================================

    async def run_all_stages(
        self,
        hara_study_id: str,
        fire_webhooks: bool          = True,
        project_id:    Optional[str] = None,
        requested_by:  Optional[str] = None,
    ) -> dict:
        """ 
    Runs stages 1→2→3→4 in sequence and persists verify state to hara_studies.

    Writes the same fields as the frontend's `save_verify_result` endpoint, so
    both code paths converge on identical state regardless of how verify
    was invoked. Clears `needs_reverification` on completion.

    Args:
        hara_study_id: study to verify
        fire_webhooks: when True, fires one combined webhook at the end.
                       Set False if the caller (e.g. future generate_all)
                       will fire its own combined event.
        project_id:    required when fire_webhooks=True
        requested_by:  user email/id; stored as last_verified_by

    Returns:
        {"stages": [s1, s2, s3, s4], "total_fixes": int}
    """
        logger.info("Verify orchestrator starting for study=%s", hara_study_id)

        s1 = await self.run_stage_1(hara_study_id)
        s2 = await self.run_stage_2(hara_study_id)
        s3 = await self.run_stage_3(hara_study_id)
        s4 = await self.run_stage_4(hara_study_id)

        stages = [s1, s2, s3, s4]
        total_fixes = sum(s.issues_fixed for s in stages)

        # Persist verify state — matches save_verify_result endpoint schema
        now_iso = datetime.utcnow().isoformat()
        await self.studies_col.update_one(
            {"_id": ObjectId(hara_study_id)},
            {"$set": {
                "last_verified_at":   now_iso,
                "last_verified_by":   requested_by or "system",
                "last_verify_result": {
                    "stages":      [s.model_dump(by_alias=True) for s in stages],
                    "total_fixes": total_fixes,
                },
                "needs_reverification": False,
                "updated_at":           now_iso,
            }},
        )

        if fire_webhooks and project_id and requested_by:
            await trigger_hara_update_webhook(
                project_id  = project_id,
                user_email  = requested_by,
                update_type = "risk_assessment",
                hara_id     = hara_study_id,
                metadata    = {"changeType": "verify_all", "fixed": total_fixes},
            )

        logger.info(
            "Verify orchestrator done study=%s total_fixed=%d",
            hara_study_id, total_fixes,
        )

        return {"stages": stages, "total_fixes": total_fixes}

    def _build_stage4_row(
        self,
        aid: str,
        a: dict,
        hazard_by_user_id: dict,
        scenario_by_id: dict,
    ) -> dict:
        hazard   = hazard_by_user_id.get(a.get("hazard_id") or "") or {}
        scenario = scenario_by_id.get(a.get("scenario_id") or "") or {}
        return {
            "id":              aid,
            "hazard_id":       a.get("hazard_id"),
            "hazard_name":     hazard.get("name"),
            "scenario":        _shorten(scenario.get("scenario"), 200),
            "hazardous_event": _shorten(a.get("hazardous_event"), 200),
            "severity":        a.get("severity"),
            "controllability": a.get("controllability"),
        }

    def _apply_median_to_cluster(
        self,
        cluster: list[str],
        field: str,
        order: list[str],
        eligible_by_id: dict[str, dict],
        patches: dict[str, dict[str, object]],
    ) -> None:
        rank = {v: i for i, v in enumerate(order)}
        nums = []
        for aid in cluster:
            doc = eligible_by_id.get(aid)
            if not doc:
                continue
            val = doc.get(field)
            if val in rank:
                nums.append(rank[val])
        if len(nums) < 2:
            return
        nums.sort()
        median_idx = len(nums) // 2
        median_value = order[nums[median_idx]]

        for aid in cluster:
            doc = eligible_by_id.get(aid)
            if not doc:
                continue
            current = doc.get(field)
            if current not in rank:
                continue
            if current == median_value:
                continue
            patches[aid][field] = median_value
            rationale_field = {
                "severity":        "severity_rationale",
                "controllability": "controllability_rationale",
            }[field]
            existing_rat = (doc.get(rationale_field) or "").strip()
            note = (
                f"[Stage 4 — adjusted to {median_value} for consistency across "
                f"{len(cluster)} similar rows in the analysis.]"
            )
            patches[aid][rationale_field] = (
                f"{note} Original: {existing_rat}" if existing_rat else note
            )


def _shorten(text: object, limit: int) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _truncate_log(val: Any, max_len: int = 200) -> Any:
    if isinstance(val, str) and len(val) > max_len:
        return val[:max_len] + "…"
    return val