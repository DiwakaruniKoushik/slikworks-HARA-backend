# app/services/acceptance_criteria_service.py

"""
Acceptance Criteria Service — ISO 21448 SOTIF HARA

Operates on hara_risk_assessments (not hara_hazards).
Crash type is inferred from hazardous_event text per assessment.
S rating comes from assessment.severity directly.

Formula chain (ISO 21448 Annex C):
    B  = M / A
    AH = 1 / (B × Y)
    T  = −ln(1 − 0.95) / AH

Y source: S0→2, S1→5, S2→10, S3→20. Engineer may override Y.
Y_system (system-computed) is stored immutably for audit trail.
Changing Y or crash_type sets statement_stale=True.
"""

import asyncio
import json
import logging
import math
from datetime import datetime
from typing import Optional

from bson import ObjectId
from fastapi import HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from anthropic import AsyncAnthropic

from app.config import settings
from app.repos.statistics_repo import StatisticsRepository, SUPPORTED_HAZARD_CATEGORIES
from app.services.rag_service import _fetch_rag_context

logger = logging.getLogger(__name__)

_ALPHA            = 0.95
_LN_1_MINUS_ALPHA = -math.log(1 - _ALPHA)

_S_TO_Y: dict[str, int] = {"S0": 2, "S1": 5, "S2": 10, "S3": 20}

_BATCH_SUGGEST = 10
_BATCH_AC      = 5

_CRASH_TYPE_LABELS: dict[str, str] = {
    "rear_end":           "Rear-End",
    "head_on":            "Head-On",
    "angle_intersection": "Angle / Intersection",
    "sideswipe_same":     "Sideswipe — Same Direction",
    "sideswipe_opposite": "Sideswipe — Opposite Direction",
    "rear_to_rear":       "Rear-to-Rear",
    "pedestrian":         "Pedestrian Involvement",
    "cyclist":            "Cyclist Involvement",
    "rollover":           "Rollover / Loss of Control",
}

_CRASH_TYPE_SYSTEM_PROMPT = """You are an expert ISO 21448 SOTIF functional safety engineer.
Given a hazardous event description, determine which crash type it would most likely cause.

Return ONLY a valid JSON object — no markdown, no explanation, no preamble:
{
  "crash_type": "<one of the supported types below>",
  "rationale": "<one sentence: which physical mechanism leads to this crash type>"
}

Supported crash types:
- rear_end           → ego vehicle strikes a vehicle ahead, or is struck from behind
- head_on            → frontal collision with oncoming traffic
- angle_intersection → collision at an intersection or crossing angle
- sideswipe_same     → side collision with vehicle in same direction
- sideswipe_opposite → side collision with vehicle in opposite direction
- rear_to_rear       → two vehicles collide rear-to-rear (both reversing)
- pedestrian         → ego vehicle strikes a pedestrian
- cyclist            → ego vehicle strikes a cyclist
- rollover           → vehicle rolls over or loses control without striking another vehicle

Select the single most likely primary crash type."""

_AC_STATEMENT_SYSTEM_PROMPT = """You are an expert ISO 21448 SOTIF functional safety engineer
writing formal acceptance criteria for a safety case document.

Generate a single acceptance criterion statement using GAMAB framework language.

Requirements:
1. Explicitly reference the GAMAB framework by name
2. State AH in both scientific notation AND plain language (e.g. 1 in 27,373,870 km)
3. Reference the specific crash type and vehicle type
4. State the severity rating as justification for safety margin Y
5. State T as the required zero-incident validation effort at 95% statistical confidence
6. State the criterion applies within the defined ODD only
7. Professional, single paragraph, suitable for a safety case document

Return ONLY a valid JSON object — no markdown, no explanation:
{
  "statement": "<full acceptance criterion statement as a single paragraph>"
}"""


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
        raise ValueError(f"No JSON object found: {text[:200]}")
    return json.loads(text[start: end + 1])


def _compute_formula(b_km: int, y: int) -> tuple[float, int]:
    ah = 1.0 / (b_km * y)
    t  = round(_LN_1_MINUS_ALPHA / ah)
    return ah, t


def _ac_to_api(ac: dict) -> dict:
    return {
        "B_km":          ac.get("B_km"),
        "Y":             ac.get("Y"),
        "Y_system":      ac.get("Y_system"),
        "AH":            ac.get("AH"),
        "alpha":         ac.get("alpha", _ALPHA),
        "T_km":          ac.get("T_km"),
        "sRating":       ac.get("s_rating"),
        "statement":     ac.get("statement"),
        "statementStale": ac.get("statement_stale", False),
        "generatedAt":   ac.get("generated_at"),
    }


class AcceptanceCriteriaService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db          = db
        self.stats_repo  = StatisticsRepository(db)
        self.ra_col      = db["hara_risk_assessments"]
        self.hazards_col = db["hara_hazards"]
        self.vehicle_col = db["hara_vehicle_info"]
        self.studies_col = db["hara_studies"]

    # ── Guards ────────────────────────────────────────────────────────────────

    def _get_client(self) -> AsyncAnthropic:
        if not settings.ANTHROPIC_API_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ANTHROPIC_API_KEY is not configured.",
            )
        return AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)

    async def _validate_sotif(self, hara_study_id: str) -> None:
        doc = await self.studies_col.find_one({"_id": ObjectId(hara_study_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="HARA study not found")
        if doc.get("study_type", "iso26262") != "sotif":
            raise HTTPException(
                status_code=400,
                detail="Acceptance criteria are only available for SOTIF (ISO 21448) studies.",
            )

    async def _get_vehicle_type(self, hara_study_id: str) -> Optional[str]:
        doc = await self.vehicle_col.find_one({"hara_study_id": hara_study_id})
        return (doc or {}).get("vehicle_type")

    async def _get_assessment(self, assessment_id: str) -> dict:
        doc = await self.ra_col.find_one({"_id": ObjectId(assessment_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Risk assessment not found")
        return doc

    async def _hazard_name(self, hara_study_id: str, hazard_id: str) -> str:
        doc = await self.hazards_col.find_one({"hara_study_id": hara_study_id, "hazard_id": hazard_id})
        return (doc or {}).get("name", "")

    # ── Crash type suggestion ─────────────────────────────────────────────────

    async def _suggest_crash_type(
        self,
        client:     AsyncAnthropic,
        assessment: dict,
    ) -> Optional[str]:
        hazardous_event = (assessment.get("hazardous_event") or "").strip()
        if not hazardous_event:
            return None

        hazard_name = await self._hazard_name(
            assessment.get("hara_study_id", ""),
            assessment.get("hazard_id", ""),
        )

        prompt = (
            f"Hazardous event: {hazardous_event}\n"
            f"Hazard name: {hazard_name or 'Not provided'}\n\n"
            "What crash type would this hazardous event most likely cause?"
        )

        try:
            msg = await client.messages.create(
                model       = "claude-sonnet-4-20250514",
                max_tokens  = 256,
                temperature = 0,
                system      = [{"type": "text", "text": _CRASH_TYPE_SYSTEM_PROMPT,
                                "cache_control": {"type": "ephemeral"}}],
                messages    = [{"role": "user", "content": prompt}],
            )
            data = _extract_json(msg.content[0].text)
            ct   = data.get("crash_type", "").strip().lower()
            return ct if ct in SUPPORTED_HAZARD_CATEGORIES else None
        except Exception as exc:
            logger.error(f"[AC] Crash type suggestion failed for {assessment['_id']}: {exc}")
            return None

    # ── Statement generation ──────────────────────────────────────────────────

    async def _generate_statement(
        self,
        client:          AsyncAnthropic,
        hazardous_event: str,
        hazard_name:     str,
        vehicle_type:    str,
        crash_type:      str,
        s_rating:        str,
        y:               int,
        b_km:            int,
        ah:              float,
        t_km:            int,
        rag_context:     str = "",
    ) -> str:
        label    = _CRASH_TYPE_LABELS.get(crash_type, crash_type)
        ah_plain = f"1 in {round(1 / ah):,} km" if ah > 0 else "N/A"
        rag_blk  = f"\n\nISO 21448 Reference Context:\n{rag_context}" if rag_context else ""

        prompt = (
            f"Hazardous Event: {hazardous_event}\n"
            f"Hazard: {hazard_name or 'Not provided'}\n"
            f"Vehicle Type: {vehicle_type}\n"
            f"Crash Type: {label}\n"
            f"Severity Rating: {s_rating} (justification for Y = {y}×)\n\n"
            f"ISO 21448 Annex C Values:\n"
            f"  B  = {b_km:,} km\n"
            f"  Y  = {y}× (from {s_rating})\n"
            f"  AH = {ah:.3e}/km  ({ah_plain})\n"
            f"  α  = 95%\n"
            f"  T  = {t_km:,} km"
            f"{rag_blk}\n\n"
            "Generate the formal GAMAB acceptance criterion statement."
        )

        try:
            msg = await client.messages.create(
                model       = "claude-sonnet-4-20250514",
                max_tokens  = 512,
                temperature = 0,
                system      = [{"type": "text", "text": _AC_STATEMENT_SYSTEM_PROMPT,
                                "cache_control": {"type": "ephemeral"}}],
                messages    = [{"role": "user", "content": prompt}],
            )
            return _extract_json(msg.content[0].text).get("statement", "")
        except Exception as exc:
            logger.error(f"[AC] Statement generation failed: {exc}")
            return ""

    # ── Core: build ac subdoc ─────────────────────────────────────────────────

    async def _build_ac(
        self,
        client:         AsyncAnthropic,
        assessment:     dict,
        vehicle_type:   str,
        crash_type:     Optional[str] = None,
        y_override:     Optional[int] = None,
        statement_only: bool          = False,
    ) -> Optional[dict]:
        """
        Builds the ac subdoc for one assessment.
        statement_only=True reuses existing formula values, only reruns statement.
        """
        hazardous_event = (assessment.get("hazardous_event") or "").strip()
        s_rating        = assessment.get("severity")
        used_ct         = crash_type or assessment.get("crash_type")

        if not hazardous_event or not s_rating or not used_ct:
            return None
        if s_rating not in _S_TO_Y:
            return None

        existing_ac = assessment.get("ac") or {}
        y_system    = _S_TO_Y[s_rating]

        if statement_only:
            b_km = existing_ac.get("B_km")
            y    = y_override if y_override is not None else existing_ac.get("Y", y_system)
            if not b_km or not y:
                return None
            ah, t = _compute_formula(b_km, y)
        else:
            baseline = await self.stats_repo.get_baseline(vehicle_type, used_ct)
            if not baseline or not baseline.get("b_km"):
                logger.warning(f"[AC] No stats for {vehicle_type}/{used_ct}")
                return None
            b_km = baseline["b_km"]
            y    = y_override if y_override is not None else existing_ac.get("Y", y_system)
            ah, t = _compute_formula(b_km, y)

        hazard_name = await self._hazard_name(
            assessment.get("hara_study_id", ""),
            assessment.get("hazard_id", ""),
        )

        rag_context, _ = await _fetch_rag_context(
            hazard_name        = hazard_name,
            hazard_description = hazardous_event,
            scenario_description = (
                f"ISO 21448 SOTIF AC for "
                f"{_CRASH_TYPE_LABELS.get(used_ct, used_ct)} — {vehicle_type}"
            ),
            standard = "iso21448",
        )

        statement = await self._generate_statement(
            client          = client,
            hazardous_event = hazardous_event,
            hazard_name     = hazard_name,
            vehicle_type    = vehicle_type,
            crash_type      = used_ct,
            s_rating        = s_rating,
            y               = y,
            b_km            = b_km,
            ah              = ah,
            t_km            = t,
            rag_context     = rag_context,
        )

        logger.info(
            f"[AC] {assessment.get('hazard_id')}/{assessment.get('scenario_id')} — "
            f"crash={used_ct}, {s_rating}→Y={y}×, B={b_km:,}, T={t:,} km"
        )

        return {
            "B_km":            b_km,
            "Y":               y,
            "Y_system":        y_system,
            "AH":              ah,
            "alpha":           _ALPHA,
            "T_km":            t,
            "s_rating":        s_rating,
            "statement":       statement,
            "statement_stale": False,
            "generated_at":    datetime.utcnow(),
        }

    # ── Public: single assessment (drawer auto-trigger) ───────────────────────

    async def generate_ac_for_single(
        self,
        assessment_id: str,
        hara_study_id: str,
    ) -> dict:
        await self._validate_sotif(hara_study_id)
        assessment = await self._get_assessment(assessment_id)

        if assessment.get("not_applicable"):
            raise HTTPException(status_code=400, detail="Assessment is not applicable")
        if not assessment.get("hazardous_event"):
            raise HTTPException(status_code=422, detail="No hazardous event — generate risk assessments first")
        if not assessment.get("severity"):
            raise HTTPException(status_code=422, detail="No severity rating — generate risk assessments first")

        vehicle_type = await self._get_vehicle_type(hara_study_id)
        if not vehicle_type:
            raise HTTPException(status_code=422, detail="Vehicle type not set — configure vehicle information first")

        client = self._get_client()

        crash_type   = assessment.get("crash_type")
        ai_suggested = False
        if not crash_type:
            crash_type   = await self._suggest_crash_type(client, assessment)
            ai_suggested = bool(crash_type)

        if not crash_type:
            raise HTTPException(
                status_code=422,
                detail="Could not determine crash type — set manually",
            )

        ac = await self._build_ac(client, assessment, vehicle_type, crash_type=crash_type)
        if not ac:
            raise HTTPException(
                status_code=422,
                detail="Could not compute AC — check vehicle type and statistics data",
            )

        await self.ra_col.update_one(
            {"_id": ObjectId(assessment_id)},
            {"$set": {
                "crash_type":              crash_type,
                "crash_type_ai_suggested": ai_suggested,
                "ac":                      ac,
                "updated_at":              datetime.utcnow(),
            }},
        )
        return await self._format(assessment_id)

    # ── Public: update crash type → recompute formula, mark stale ─────────────

    async def update_crash_type(
        self,
        assessment_id: str,
        hara_study_id: str,
        crash_type:    str,
    ) -> dict:
        await self._validate_sotif(hara_study_id)

        if crash_type not in SUPPORTED_HAZARD_CATEGORIES:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported crash_type '{crash_type}'. Supported: {sorted(SUPPORTED_HAZARD_CATEGORIES)}",
            )

        assessment   = await self._get_assessment(assessment_id)
        vehicle_type = await self._get_vehicle_type(hara_study_id)
        if not vehicle_type:
            raise HTTPException(status_code=422, detail="Vehicle type not set")

        baseline = await self.stats_repo.get_baseline(vehicle_type, crash_type)
        if not baseline or not baseline.get("b_km"):
            raise HTTPException(
                status_code=422,
                detail=f"No statistics for vehicle_type='{vehicle_type}', crash_type='{crash_type}'",
            )

        existing_ac = assessment.get("ac") or {}
        s_rating    = assessment.get("severity")
        b_km        = baseline["b_km"]
        y_system    = _S_TO_Y.get(s_rating, 10) if s_rating else 10
        y           = existing_ac.get("Y", y_system)
        ah, t       = _compute_formula(b_km, y)

        await self.ra_col.update_one(
            {"_id": ObjectId(assessment_id)},
            {"$set": {
                "crash_type":              crash_type,
                "crash_type_ai_suggested": False,
                "ac": {
                    **existing_ac,
                    "B_km":            b_km,
                    "Y":               y,
                    "Y_system":        y_system,
                    "AH":              ah,
                    "alpha":           _ALPHA,
                    "T_km":            t,
                    "s_rating":        s_rating or existing_ac.get("s_rating"),
                    "statement_stale": True,
                },
                "updated_at": datetime.utcnow(),
            }},
        )
        return await self._format(assessment_id)

    # ── Public: update Y → recompute formula, mark stale ──────────────────────

    async def update_y(
        self,
        assessment_id: str,
        hara_study_id: str,
        new_y:         int,
    ) -> dict:
        await self._validate_sotif(hara_study_id)

        if new_y < 1:
            raise HTTPException(status_code=422, detail="Y must be ≥ 1")

        assessment  = await self._get_assessment(assessment_id)
        existing_ac = assessment.get("ac") or {}
        b_km        = existing_ac.get("B_km")

        if not b_km:
            raise HTTPException(status_code=422, detail="No AC data yet — generate AC first")

        ah, t = _compute_formula(b_km, new_y)

        await self.ra_col.update_one(
            {"_id": ObjectId(assessment_id)},
            {"$set": {
                "ac": {**existing_ac, "Y": new_y, "AH": ah, "T_km": t, "statement_stale": True},
                "updated_at": datetime.utcnow(),
            }},
        )
        return await self._format(assessment_id)

    
    async def update_alpha(
        self,
        assessment_id: str,
        hara_study_id: str,
        new_alpha:     float,
    ) -> dict:
        """
        Update statistical confidence α and recompute T.
        Marks statement_stale=True. Y and B are unchanged.
        new_alpha must be between 0 and 1 exclusive.
        """
        await self._validate_sotif(hara_study_id)
 
        if not (0 < new_alpha < 1):
            raise HTTPException(
                status_code=422,
                detail="Alpha must be between 0 and 1 exclusive (e.g. 0.95 for 95%)",
            )
 
        assessment  = await self._get_assessment(assessment_id)
        existing_ac = assessment.get("ac") or {}
        b_km        = existing_ac.get("B_km")
        y           = existing_ac.get("Y")
 
        if not b_km or not y:
            raise HTTPException(status_code=422, detail="No AC data yet — generate AC first")
 
        import math
        t = round(-math.log(1 - new_alpha) / (1.0 / (b_km * y)))
 
        await self.ra_col.update_one(
            {"_id": ObjectId(assessment_id)},
            {"$set": {
                "ac": {
                    **existing_ac,
                    "alpha":           new_alpha,
                    "T_km":            t,
                    "statement_stale": True,
                },
                "updated_at": datetime.utcnow(),
            }},
        )
        return await self._format(assessment_id)
    # ── Public: regenerate statement only ─────────────────────────────────────

    async def regenerate_statement(
        self,
        assessment_id: str,
        hara_study_id: str,
    ) -> dict:
        await self._validate_sotif(hara_study_id)

        assessment   = await self._get_assessment(assessment_id)
        vehicle_type = await self._get_vehicle_type(hara_study_id)
        if not vehicle_type:
            raise HTTPException(status_code=422, detail="Vehicle type not set")

        client = self._get_client()
        ac     = await self._build_ac(client, assessment, vehicle_type, statement_only=True)
        if not ac:
            raise HTTPException(
                status_code=422,
                detail="Cannot regenerate — missing crash type, severity, or existing formula values",
            )

        await self.ra_col.update_one(
            {"_id": ObjectId(assessment_id)},
            {"$set": {"ac": ac, "updated_at": datetime.utcnow()}},
        )
        return await self._format(assessment_id)

    # ── Public: bulk for generate_all pass 2 ──────────────────────────────────

    async def generate_ac_for_assessment_ids(
        self,
        assessment_ids: list[str],
        hara_study_id:  str,
        vehicle_type:   str,
    ) -> tuple[int, int]:
        """Returns (generated, failed). Called from risk_assessment_service pass 2."""
        if not assessment_ids:
            return 0, 0

        client    = self._get_client()
        generated = 0
        failed    = 0

        async def _safe(aid: str) -> bool:
            try:
                doc = await self.ra_col.find_one({"_id": ObjectId(aid)})
                if not doc or doc.get("not_applicable"):
                    return False
                if not doc.get("hazardous_event") or not doc.get("severity"):
                    return False

                crash_type   = doc.get("crash_type")
                ai_suggested = False
                if not crash_type:
                    crash_type   = await self._suggest_crash_type(client, doc)
                    ai_suggested = bool(crash_type)
                if not crash_type:
                    return False

                ac = await self._build_ac(client, doc, vehicle_type, crash_type=crash_type)
                if not ac:
                    return False

                await self.ra_col.update_one(
                    {"_id": ObjectId(aid)},
                    {"$set": {
                        "crash_type":              crash_type,
                        "crash_type_ai_suggested": ai_suggested,
                        "ac":                      ac,
                        "updated_at":              datetime.utcnow(),
                    }},
                )
                return True
            except Exception as exc:
                logger.error(f"[AC] Pass 2 failed for {aid}: {exc}")
                return False

        for i in range(0, len(assessment_ids), _BATCH_AC):
            batch   = assessment_ids[i: i + _BATCH_AC]
            results = await asyncio.gather(*[_safe(aid) for aid in batch])
            for r in results:
                if r:
                    generated += 1
                else:
                    failed += 1
            logger.info(f"[AC] Pass 2 batch {i // _BATCH_AC + 1} done ({i + len(batch)}/{len(assessment_ids)})")

        return generated, failed

    # ── Response helper ────────────────────────────────────────────────────────

    async def _format(self, assessment_id: str) -> dict:
        doc = await self.ra_col.find_one({"_id": ObjectId(assessment_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Assessment not found after update")
        ac = doc.get("ac")
        return {
            "assessmentId":         str(doc["_id"]),
            "haraStudyId":          doc.get("hara_study_id"),
            "hazardId":             doc.get("hazard_id"),
            "scenarioId":           doc.get("scenario_id"),
            "hazardousEvent":       doc.get("hazardous_event"),
            "severity":             doc.get("severity"),
            "notApplicable":        doc.get("not_applicable", False),
            "crashType":            doc.get("crash_type"),
            "crashTypeAiSuggested": doc.get("crash_type_ai_suggested", False),
            "ac":                   _ac_to_api(ac) if ac else None,
        }
        
    async def generate_ac_bulk_backfill(self, hara_study_id: str) -> dict:
        """
        Generate AC for all existing assessments that are missing it.
        Covers assessments that predated the AC feature or where pass 2 failed.
        """
        await self._validate_sotif(hara_study_id)

        vehicle_type = await self._get_vehicle_type(hara_study_id)
        if not vehicle_type:
            raise HTTPException(status_code=422, detail="Vehicle type not set — configure vehicle information first")

        cursor = self.ra_col.find({
            "hara_study_id":   hara_study_id,
            "not_applicable":  {"$ne": True},
            "hazardous_event": {"$exists": True, "$ne": None},
            "severity":        {"$exists": True, "$ne": None},
            "$or": [
                {"ac": {"$exists": False}},
                {"ac": None},
            ],
        })
        docs = await cursor.to_list(length=None)

        if not docs:
            return {"generated": 0, "failed": 0, "alreadyComplete": 0, "message": "All assessments already have AC."}

        assessment_ids = [str(d["_id"]) for d in docs]
        generated, failed = await self.generate_ac_for_assessment_ids(
            assessment_ids = assessment_ids,
            hara_study_id  = hara_study_id,
            vehicle_type   = vehicle_type,
        )

        return {
            "generated":      generated,
            "failed":         failed,
            "total":          len(assessment_ids),
            "message":        f"Generated AC for {generated} assessment(s).",
        }