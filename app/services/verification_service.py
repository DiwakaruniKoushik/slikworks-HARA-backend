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
from typing import Any

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import UpdateOne

from app.models.risk_assessment import compute_asil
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

logger = logging.getLogger(__name__)


NO_HAZARDOUS_EVENT_TEXT      = "No Hazardous Event"
NO_HAZARDOUS_EVENT_RATIONALE = (
    "No rationale — no hazardous event was identified for this hazard / operating scenario combination."
)


class VerificationService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db              = db
        self.hazards_col     = db["hara_hazards"]
        self.scenarios_col   = db["hara_operating_scenarios"]
        self.mappings_col    = db["hara_mappings"]
        self.assessments_col = db["hara_risk_assessments"]
        self.vehicle_info_col = db["hara_vehicle_info"]
        self.repo            = RiskAssessmentRepository(db)
        self._ra_service     = RiskAssessmentService(db)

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
        """
        Group HaraHazard docs by their user-facing `hazard_id` (e.g. "H-1").
        Keep the oldest of each group, delete the rest.
        Cascade: delete the mapping (which keys on hazard's mongo _id) and the
        risk assessments (which key on the user-facing hazard_id).
        """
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
        # We delete the mapping document by the duplicate's mongo _id (string),
        # since HaraMapping.hazard_id == hazard's mongo _id.
        dup_mongo_id_strs: list[str] = []
        # We delete assessments by the user-facing hazard_id. Since all dups in
        # a group share the same user-facing id, only the kept hazard with that
        # id should remain — but if its assessments survive we don't want to
        # accidentally delete them. So we only delete assessments belonging to
        # mongo IDs of duplicate hazards that the mapping points at. Easier path:
        # because assessment.hazard_id stores the user-facing id, we'd delete
        # all assessments with that user_id, then they'd be re-created by the
        # missing-assessment sweep. That's safe — keeps integrity.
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

        # Delete the duplicate hazard documents
        result = await self.hazards_col.delete_many({"_id": {"$in": dup_mongo_ids}})

        # Delete mapping documents that referenced the duplicate hazard mongo _ids.
        # The kept hazard's mongo _id is different, so its mapping is preserved.
        await self.mappings_col.delete_many({
            "hara_study_id": hara_study_id,
            "hazard_id":     {"$in": dup_mongo_id_strs},
        })

        # Don't delete assessments under the user-facing IDs blindly —
        # the kept hazard still has the same user-facing id and may have valid
        # assessments. Orphan sweep (sub-check 4) will clean any assessment whose
        # scenario or hazard_id no longer exists.
        return result.deleted_count

    # ── Sub-check 2: Deduplicate scenarios per hazard ─────────────────────────

    async def _dedupe_scenarios_per_hazard(self, hara_study_id: str) -> int:
        """
        For each hazard's mapping, if two scenarios in operating_scenario_ids
        share the same user-facing `operating_scenario_id`, keep the first and
        remove the others from THIS mapping only (scenarios stay study-wide).
        Also delete the corresponding (hazard, scenario) risk assessments,
        keying the assessment by the hazard's user-facing id.
        """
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
                    continue   # unknown scenario → caught by orphan sweep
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

            # Delete assessments for (this hazard's user-facing id, removed scenarios)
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
        """
        Group assessments by (hazard_id, scenario_id). Keep best one of each
        group. Preference: is_generated=True > newer updated_at.
        """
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
        """
        Delete assessments whose hazard_id (user-facing) is not in any current
        hazard, or whose scenario_id (mongo _id) is not in any current scenario.
        """
        mongo_to_user_hazard, _ = await self._load_hazard_lookups(hara_study_id)
        valid_hazard_user_ids = {v for v in mongo_to_user_hazard.values() if v}

        valid_scenario_mongo_ids: set[str] = set()
        async for d in self.scenarios_col.find(
            {"hara_study_id": hara_study_id}, {"_id": 1}
        ):
            valid_scenario_mongo_ids.add(str(d["_id"]))

        result = await self.assessments_col.delete_many({
            "hara_study_id": hara_study_id,
            "$or": [
                {"hazard_id":   {"$nin": list(valid_hazard_user_ids)}},
                {"scenario_id": {"$nin": list(valid_scenario_mongo_ids)}},
            ],
        })
        return result.deleted_count

    # ── Sub-check 5: Fill blank hazardous events ──────────────────────────────

    async def _fill_blank_hazardous_events(self, hara_study_id: str) -> int:
        """
        Two-part fix:
        (a) Update existing assessments whose hazardous_event is null, empty,
            whitespace only, or just a dash character — set to "No Hazardous Event".
        (b) Create assessments for every (hazard, scenario) pair in the mappings
            that has no row yet. Stores the hazard's USER-FACING id in
            assessment.hazard_id (matches what the frontend looks up).
        Skips rows flagged not_applicable=True.
        """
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
                    "hazardous_event_rationale": NO_HAZARDOUS_EVENT_RATIONALE,
                    "updated_at":                datetime.utcnow(),
                },
            },
        )

        # (b) Create missing assessments — translate mapping's hazard mongo_id
        # to the user-facing hazard_id before inserting.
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
                    "hazard_id":                 h,   # user-facing, e.g. "H-1"
                    "scenario_id":               s,   # mongo _id string
                    "hazardous_event":           NO_HAZARDOUS_EVENT_TEXT,
                    "hazardous_event_rationale": NO_HAZARDOUS_EVENT_RATIONALE,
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

    # Fields on each document type that should be cleaned
    _HAZARD_TEXT_FIELDS = ("description",)
    _SCENARIO_TEXT_FIELDS = ("scenario", "exposure_rationale")
    _ASSESSMENT_TEXT_FIELDS = (
        "hazardous_event",
        "hazardous_event_rationale",
        "severity_rationale",
        "controllability_rationale",
        "safety_goal",
        "safe_state",
        "not_applicable_reason",
    )
    # Stub rows from Stage 1 — don't grammar-check or expand abbreviations in them
    _STAGE1_STUB_VALUES = {NO_HAZARDOUS_EVENT_TEXT, NO_HAZARDOUS_EVENT_RATIONALE}

    async def run_stage_2(self, hara_study_id: str) -> Stage2VerifyResponse:
        """
        Text quality sweep — runs three passes on every text field across
        hazards, scenarios, and risk assessments for this study:
            A. expand abbreviations on first occurrence (per-document scope)
            B. convert imperial units to metric
            C. grammar / spelling fixes via LLM
        Stub rows from Stage 1 are skipped.
        Changes are persisted via bulk_write and recorded in change_log.
        """
        logger.info("Stage 2 verification starting for study=%s", hara_study_id)
        details = Stage2Details()

        hazard_docs    = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(None)
        scenario_docs  = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(None)
        assessment_docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)

        # Per-document edit plans. Each plan: {field: new_value}
        hazard_plans: dict[Any, dict[str, str]]     = defaultdict(dict)
        scenario_plans: dict[Any, dict[str, str]]   = defaultdict(dict)
        assessment_plans: dict[Any, dict[str, str]] = defaultdict(dict)

        # ── Passes A + B run synchronously per doc (cheap, deterministic) ────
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

        # ── Pass C: grammar — one LLM call per document, parallelized ────────
        grammar_tasks = []
        grammar_targets: list[tuple[str, Any, dict]] = []   # (kind, _id, post-AB-fields)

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

        # ── Persist all edits ─────────────────────────────────────────────────
        await self._persist_stage_2_plans(
            hara_study_id, hazard_plans, scenario_plans, assessment_plans, assessment_docs,
        )

        # Count unique fields touched (across A/B/C, deduped)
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
        """True if this assessment is a Stage 1 'No Hazardous Event' stub."""
        he = doc.get("hazardous_event")
        return he in self._STAGE1_STUB_VALUES

    def _apply_text_quality_passes_ab(
        self,
        doc: dict,
        fields: tuple[str, ...],
        plan: dict[str, str],
        details: Stage2Details,
    ) -> None:
        """
        Run the abbreviation expansion (A) and unit conversion (B) passes
        on every relevant text field of `doc`. Mutates `plan` and `details`.
        Per-document scope: an abbreviation is expanded only on its first
        occurrence WITHIN THIS DOCUMENT.
        """
        already_expanded: set[str] = set()
        for field in fields:
            original = doc.get(field) or ""
            if not original.strip():
                continue
            current = original

            # A: abbreviations
            current, expanded = expand_abbreviations_in_text(current, already_expanded)
            if expanded:
                details.abbreviations_expanded += len(expanded)

            # B: units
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
        """Write all collected edits in bulk and append change_log entries."""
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

        # Build change_log entries on the assessment docs that were edited.
        # Skip log entries for stub-row assessments (we won't have edited them).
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
    # STAGE 3 — ASSUMPTION COMPLIANCE
    # =========================================================================

    # Fields the LLM is allowed to modify on an assessment row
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
        Assumption-compliance sweep — for each non-stub, applicable assessment,
        ask the LLM whether it contradicts any project assumption; apply
        conservative corrections (lower scores only, rewrite rationales,
        or mark not_applicable for incompatible scenarios). Recomputes ASIL
        whenever severity or controllability changes; clears safety_goal /
        safe_state when ASIL drops to QM.
        """
        logger.info("Stage 3 verification starting for study=%s", hara_study_id)
        details = Stage3Details()

        # ── Load assumptions ─────────────────────────────────────────────────
        vehicle_info_doc = await self.vehicle_info_col.find_one(
            {"hara_study_id": hara_study_id}
        )
        raw_assumptions = (vehicle_info_doc or {}).get("assumptions") or []
        assumptions: list[str] = [
            (a.get("description") or "").strip()
            for a in raw_assumptions
            if isinstance(a, dict) and (a.get("description") or "").strip()
        ]
        details.assumptions_loaded = len(assumptions)

        if not assumptions:
            logger.info("Stage 3 skipped — no assumptions configured")
            details.skipped_no_assumptions = True
            fresh = await self.repo.get_by_study(hara_study_id)
            assessments_out = [self._ra_service._to_response(a) for a in fresh]
            return Stage3VerifyResponse(
                stage=3,
                name="Assumption Compliance",
                issues_found=0,
                issues_fixed=0,
                details=details,
                assessments=assessments_out,
            )

        # ── Load context: hazards, scenarios, assessments ────────────────────
        hazard_docs    = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(None)
        scenario_docs  = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(None)
        assessment_docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)

        hazard_by_user_id = {h.get("hazard_id"): h for h in hazard_docs if h.get("hazard_id")}
        scenario_by_id    = {str(s["_id"]): s for s in scenario_docs}

        # Group assessments by hazard (user-facing hazard_id). Skip stubs and N/A.
        hazard_buckets: dict[str, list[dict]] = defaultdict(list)
        for a in assessment_docs:
            if self._is_stage1_stub(a) or a.get("not_applicable") is True:
                continue
            hid = a.get("hazard_id")
            if not hid:
                continue
            hazard_buckets[hid].append(a)

        # ── Build LLM payloads per hazard ────────────────────────────────────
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
            fresh = await self.repo.get_by_study(hara_study_id)
            assessments_out = [self._ra_service._to_response(a) for a in fresh]
            return Stage3VerifyResponse(
                stage=3,
                name="Assumption Compliance",
                issues_found=0,
                issues_fixed=0,
                details=details,
                assessments=assessments_out,
            )

        results = await asyncio.gather(*tasks, return_exceptions=False)

        # ── Merge all patches; sanitize; apply ───────────────────────────────
        assessments_by_id = {str(a["_id"]): a for a in assessment_docs}
        ops: list[UpdateOne] = []
        now = datetime.utcnow()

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

                # Recompute ASIL if severity/controllability changed
                new_sev = sanitized.get("severity",        existing.get("severity"))
                new_ctl = sanitized.get("controllability", existing.get("controllability"))
                exposure = existing.get("exposure")
                asil_changed = False
                if (
                    ("severity" in sanitized or "controllability" in sanitized)
                    and new_sev and new_ctl and exposure
                ):
                    new_asil = compute_asil(exposure, new_sev, new_ctl)
                    if new_asil != existing.get("asil"):
                        sanitized["asil"] = new_asil
                        asil_changed = True
                        # ASIL dropped to QM → clear safety goal / safe state
                        if new_asil == "QM" and existing.get("safety_goal"):
                            sanitized["safety_goal"]    = None
                            sanitized["safety_goal_id"] = None
                            sanitized["safe_state"]     = None

                # If marked not_applicable, null out severity/controllability/asil/goals
                if sanitized.get("not_applicable") is True:
                    sanitized.setdefault("severity",                  None)
                    sanitized.setdefault("controllability",           None)
                    sanitized.setdefault("asil",                      None)
                    sanitized.setdefault("safety_goal",               None)
                    sanitized.setdefault("safety_goal_id",            None)
                    sanitized.setdefault("safe_state",                None)
                    details.rows_marked_na += 1

                if asil_changed:
                    details.asils_recomputed += 1

                details.violations_detected += 1
                details.fields_corrected    += sum(
                    1 for k in sanitized
                    if k not in ("asil", "safety_goal_id")  # don't double-count derived fields
                )

                sanitized["updated_at"] = now
                ops.append(UpdateOne({"_id": existing["_id"]}, {"$set": sanitized}))

                # Audit trail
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
                # write change_log inline (separate await per row is fine here — bounded N)
                await append_change_log(self.assessments_col, str(existing["_id"]), change_entry)

        if ops:
            await self.assessments_col.bulk_write(ops, ordered=False)

        total = details.fields_corrected
        fresh = await self.repo.get_by_study(hara_study_id)
        assessments_out = [self._ra_service._to_response(a) for a in fresh]

        logger.info(
            "Stage 3 done study=%s violations=%d fields=%d asils=%d na=%d",
            hara_study_id,
            details.violations_detected,
            details.fields_corrected,
            details.asils_recomputed,
            details.rows_marked_na,
        )

        return Stage3VerifyResponse(
            stage=3,
            name="Assumption Compliance",
            issues_found=details.violations_detected,
            issues_fixed=total,
            details=details,
            assessments=assessments_out,
        )

    def _build_stage3_row(self, a: dict, hazard: dict, scenario: dict | None) -> dict:
        """Compact payload for the LLM — only fields it needs to judge."""
        return {
            "id":                        str(a["_id"]),
            "hazard_id":                 a.get("hazard_id"),
            "hazard_name":               hazard.get("name"),
            "hazard_description":        hazard.get("description"),
            "scenario_description":      (scenario or {}).get("scenario"),
            "exposure":                  a.get("exposure")           or (scenario or {}).get("exposure"),
            "exposure_rationale":        a.get("exposure_rationale") or (scenario or {}).get("exposure_rationale"),
            "hazardous_event":           a.get("hazardous_event"),
            "hazardous_event_rationale": a.get("hazardous_event_rationale"),
            "severity":                  a.get("severity"),
            "severity_rationale":        a.get("severity_rationale"),
            "controllability":           a.get("controllability"),
            "controllability_rationale": a.get("controllability_rationale"),
            "safety_goal":               a.get("safety_goal"),
            "safe_state":                a.get("safe_state"),
            "asil":                      a.get("asil"),
        }

    def _sanitize_stage3_patch(self, patch: dict, existing: dict) -> dict:
        """
        Validate an LLM patch:
        - Only keep allowed fields.
        - Accept any valid enum value for severity / controllability — the
          assumption rules the user provided drive the direction of change.
        - Skip score changes that wouldn't actually change anything.
        - Drop empty-string rationales.
        Returns a cleaned patch dict (empty if nothing to apply).
        """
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
                # Free-text fields: ignore empty strings / non-strings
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
        Score-consistency sweep — for every applicable assessment, cluster
        rows by similar hazardous event (severity criterion) and similar
        scenario (controllability criterion). Within each cluster ≥ 2, pull
        every member's score to the cluster median (tie-broken conservative,
        i.e. upper of two middle values). Rationales are appended with a note
        explaining the consistency adjustment. ASIL is recomputed when a
        score moves; safety goal / safe state cleared on QM downgrade.
        Null scores are left untouched.
        """
        logger.info("Stage 4 verification starting for study=%s", hara_study_id)
        details = Stage4Details()

        hazard_docs     = await self.hazards_col.find({"hara_study_id": hara_study_id}).to_list(None)
        scenario_docs   = await self.scenarios_col.find({"hara_study_id": hara_study_id}).to_list(None)
        assessment_docs = await self.assessments_col.find({"hara_study_id": hara_study_id}).to_list(None)

        hazard_by_user_id = {h.get("hazard_id"): h for h in hazard_docs if h.get("hazard_id")}
        scenario_by_id    = {str(s["_id"]): s for s in scenario_docs}

        # Build the lean payload for the LLM. Skip stub rows and N/A rows.
        eligible: list[dict] = []
        eligible_by_id: dict[str, dict] = {}
        for a in assessment_docs:
            if self._is_stage1_stub(a) or a.get("not_applicable") is True:
                continue
            aid = str(a["_id"])
            eligible_by_id[aid] = a
            eligible.append(self._build_stage4_row(aid, a, hazard_by_user_id, scenario_by_id))

        if len(eligible) < 2:
            fresh = await self.repo.get_by_study(hara_study_id)
            return Stage4VerifyResponse(
                stage=4, name="Score Consistency",
                issues_found=0, issues_fixed=0, details=details,
                assessments=[self._ra_service._to_response(a) for a in fresh],
            )

        # ── Single LLM call: get both clusterings ────────────────────────────
        clusters = await cluster_for_consistency(eligible)
        sev_clusters = clusters.get("severity_clusters", [])
        ctl_clusters = clusters.get("controllability_clusters", [])
        details.severity_clusters        = len(sev_clusters)
        details.controllability_clusters = len(ctl_clusters)

        # ── Compute median + patches deterministically ───────────────────────
        patches: dict[str, dict[str, object]] = defaultdict(dict)

        for cluster in sev_clusters:
            self._apply_median_to_cluster(
                cluster, "severity", self._SEVERITY_ORDER, eligible_by_id, patches,
            )
        for cluster in ctl_clusters:
            self._apply_median_to_cluster(
                cluster, "controllability", self._CONTROLLABILITY_ORDER, eligible_by_id, patches,
            )

        # ── Recompute ASIL where severity/controllability shifted ────────────
        for aid, patch in patches.items():
            existing = eligible_by_id[aid]
            new_sev = patch.get("severity",        existing.get("severity"))
            new_ctl = patch.get("controllability", existing.get("controllability"))
            exposure = existing.get("exposure")
            if (
                ("severity" in patch or "controllability" in patch)
                and new_sev and new_ctl and exposure
            ):
                new_asil = compute_asil(exposure, new_sev, new_ctl)
                if new_asil != existing.get("asil"):
                    patch["asil"] = new_asil
                    details.asils_recomputed += 1
                    if new_asil == "QM" and existing.get("safety_goal"):
                        patch["safety_goal"]    = None
                        patch["safety_goal_id"] = None
                        patch["safe_state"]     = None

        # ── Persist + audit log ──────────────────────────────────────────────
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
        fresh = await self.repo.get_by_study(hara_study_id)
        assessments_out = [self._ra_service._to_response(a) for a in fresh]

        logger.info(
            "Stage 4 done study=%s sev_fix=%d ctl_fix=%d asils=%d rows=%d",
            hara_study_id,
            details.severity_corrections,
            details.controllability_corrections,
            details.asils_recomputed,
            details.rows_with_changes,
        )

        return Stage4VerifyResponse(
            stage=4,
            name="Score Consistency",
            issues_found=details.rows_with_changes,
            issues_fixed=details.severity_corrections + details.controllability_corrections,
            details=details,
            assessments=assessments_out,
        )

    def _build_stage4_row(
        self,
        aid: str,
        a: dict,
        hazard_by_user_id: dict,
        scenario_by_id: dict,
    ) -> dict:
        """Lean payload for the clustering LLM — no rationales, just signatures."""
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
        """
        Compute the cluster's median for `field` and queue patches for any
        member whose current value differs. Tie-break = upper-middle
        (conservative). Members with null/missing value are left alone.
        """
        rank = {v: i for i, v in enumerate(order)}
        # Gather only non-null current values for the median computation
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
        # Upper-middle index (conservative tie-break for even count)
        median_idx = len(nums) // 2
        median_value = order[nums[median_idx]]

        for aid in cluster:
            doc = eligible_by_id.get(aid)
            if not doc:
                continue
            current = doc.get(field)
            if current not in rank:
                continue  # Leave null/missing values alone (per design)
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
