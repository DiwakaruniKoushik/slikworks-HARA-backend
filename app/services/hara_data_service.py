# app/services/hara_data_service.py

"""
Business logic for HARA Operating Scenarios and Hazards.

Key responsibilities:
  - Manual + Excel bulk upload for operating scenarios
  - Manual hazard creation
  - HAZOP import: snapshot hazards + resolve F×GW links upfront
  - Response serialisation helpers
"""

import io
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from bson import ObjectId
from fastapi import HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.hara_data import (
    BulkUploadResponse,
    ExposureLevel,
    FunctionGuidewordLink,
    HaraHazardInDB,
    HaraHazardResponse,
    HazopImportRequest,
    OperatingScenarioCreate,
    OperatingScenarioInDB,
    OperatingScenarioResponse,
    OperatingScenarioUpdate,
    HaraHazardUpdate,
)
from app.repos.hara_data_repo import (
    HaraHazardRepository,
    OperatingScenarioRepository,
)

logger = logging.getLogger(__name__)

# Valid ISO 26262 exposure values accepted in Excel / manual upload
_VALID_EXPOSURE: set = {"E0", "E1", "E2", "E3", "E4"}

# ── Excel column name normalisers ─────────────────────────────────────────────
_OS_COLUMN_MAP: Dict[str, str] = {
    # Flexible aliases → canonical snake_case names
    "id":                      "operating_scenario_id",
    "operating_scenario_id":   "operating_scenario_id",
    "operatingscenarioid":     "operating_scenario_id",
    "type":                    "type",
    "scenario":                "scenario",
    "exposure":                "exposure",
    "exposure_rationale":      "exposure_rationale",
    "exposurerationale":       "exposure_rationale",
    "rationale":               "exposure_rationale",
    "image":                   "image",
}


def _normalise_columns(df: pd.DataFrame, col_map: Dict[str, str]) -> pd.DataFrame:
    """Lower-strip column names and remap using col_map."""
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df.rename(columns=col_map, inplace=True)
    return df


class HaraDataService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db          = db
        self.os_repo     = OperatingScenarioRepository(db)
        self.hazard_repo = HaraHazardRepository(db)

    # =========================================================================
    # RESPONSE HELPERS
    # =========================================================================

    def _os_to_response(self, doc: OperatingScenarioInDB) -> OperatingScenarioResponse:
        return OperatingScenarioResponse(
            id=str(doc.id),
            project_id=doc.project_id,
            hara_study_id=doc.hara_study_id,
            operating_scenario_id=doc.operating_scenario_id,
            type=doc.type,
            scenario=doc.scenario,
            exposure=doc.exposure,
            exposure_rationale=doc.exposure_rationale,
            image=doc.image,
            upload_method=doc.upload_method,
            uploaded_by=doc.uploaded_by,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )

    def _hazard_to_response(self, doc: HaraHazardInDB) -> HaraHazardResponse:
        links = [
            FunctionGuidewordLink(
                function_id=lk["function_id"],
                function_name=lk.get("function_name", ""),
                guideword_id=lk["guideword_id"],
                guideword_name=lk.get("guideword_name", ""),
            )
            for lk in (doc.function_guideword_links or [])
        ]
        return HaraHazardResponse(
            id=str(doc.id),
            project_id=doc.project_id,
            hara_study_id=doc.hara_study_id,
            hazard_id=doc.hazard_id,
            name=doc.name,
            description=doc.description,
            severity=doc.severity,
            upload_method=doc.upload_method,
            uploaded_by=doc.uploaded_by,
            source_hazop_study_id=doc.source_hazop_study_id,
            source_hazard_object_id=doc.source_hazard_object_id,
            is_synced=doc.is_synced,
            function_guideword_links=links,
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )

    # =========================================================================
    # OPERATING SCENARIOS — MANUAL
    # =========================================================================

    async def create_scenarios_bulk(
        self,
        items: List[OperatingScenarioCreate],
        upload_method: str,
        uploaded_by: str,
        project_id: str,
        hara_study_id: str,
    ) -> BulkUploadResponse:
        docs: List[dict] = []
        now = datetime.utcnow()

        for item in items:
            docs.append({
                "project_id":            project_id,
                "hara_study_id":         hara_study_id,
                "operating_scenario_id": item.operating_scenario_id,
                "type":                  item.type,
                "scenario":              item.scenario,
                "exposure":              item.exposure,
                "exposure_rationale":    item.exposure_rationale,
                "image":                 item.image,
                "upload_method":         upload_method,
                "uploaded_by":           uploaded_by,
                "created_at":            now,
                "updated_at":            now,
            })

        created = await self.os_repo.bulk_create(docs)
        return BulkUploadResponse(
            data_type="operating_scenarios",
            count=len(created),
            items=[{"id": str(c.id), "operatingScenarioId": c.operating_scenario_id} for c in created],
        )

    # =========================================================================
    # OPERATING SCENARIOS — EXCEL UPLOAD
    # =========================================================================

    async def parse_scenarios_excel(self, file_bytes: bytes) -> List[OperatingScenarioCreate]:
        """
        Parse an Excel file into a list of OperatingScenarioCreate objects.

        Required columns  : operating_scenario_id, type, scenario,
                            exposure, exposure_rationale
        Optional column   : image
        """
        try:
            df = pd.read_excel(io.BytesIO(file_bytes))
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not read Excel file: {e}",
            )

        df = _normalise_columns(df, _OS_COLUMN_MAP)
        df.dropna(how="all", inplace=True)

        required = {"operating_scenario_id", "type", "scenario", "exposure", "exposure_rationale"}
        missing  = required - set(df.columns)
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Excel is missing required columns: {sorted(missing)}. "
                    f"Expected: operating_scenario_id, type, scenario, exposure, exposure_rationale"
                ),
            )

        items: List[OperatingScenarioCreate] = []
        errors: List[str] = []

        for idx, row in df.iterrows():
            row_num = idx + 2  # 1-based, accounting for header row

            # ── required field checks ─────────────────────────────────────
            for col in required:
                if pd.isna(row.get(col)) or str(row.get(col, "")).strip() == "":
                    errors.append(f"Row {row_num}: '{col}' is empty")

            exposure_raw = str(row.get("exposure", "")).strip().upper()
            if exposure_raw not in _VALID_EXPOSURE:
                errors.append(
                    f"Row {row_num}: exposure '{exposure_raw}' is invalid. "
                    f"Must be one of {sorted(_VALID_EXPOSURE)}"
                )
                continue

            if errors:
                continue  # accumulate all errors before raising

            items.append(
                OperatingScenarioCreate(
                    operatingScenarioId=str(row["operating_scenario_id"]).strip(),
                    type=str(row["type"]).strip(),
                    scenario=str(row["scenario"]).strip(),
                    exposure=exposure_raw,  # type: ignore[arg-type]
                    exposureRationale=str(row["exposure_rationale"]).strip(),
                    image=str(row["image"]).strip() if "image" in df.columns and not pd.isna(row.get("image")) else None,
                )
            )

        if errors:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"message": "Excel validation failed", "errors": errors},
            )

        if not items:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Excel file contained no valid rows after parsing.",
            )

        return items

    # =========================================================================
    # OPERATING SCENARIOS — CRUD
    # =========================================================================

    async def get_scenarios_by_study(self, hara_study_id: str) -> List[OperatingScenarioResponse]:
        docs = await self.os_repo.get_by_study(hara_study_id)
        return [self._os_to_response(d) for d in docs]

    async def update_scenario(
        self,
        scenario_id: str,
        data: OperatingScenarioUpdate,
    ) -> OperatingScenarioResponse:
        updated = await self.os_repo.update(scenario_id, data)
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Operating scenario not found")
        return self._os_to_response(updated)

    async def delete_scenario(self, scenario_id: str) -> dict:
        deleted = await self.os_repo.delete(scenario_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Operating scenario not found")
        return {"success": True, "message": "Operating scenario deleted"}

    # =========================================================================
    # HAZARDS — HAZOP IMPORT
    #
    # Flow:
    #   1. Load all hazard mapping documents for the source HAZOP study
    #   2. For each hazard_id referenced in mappings, load the hazard doc
    #      from hazop_hazards collection
    #   3. Resolve function + guideword names for each mapping
    #   4. Snapshot-copy into hara_hazards, skipping duplicates
    # =========================================================================

    async def import_hazards_from_hazop(
        self,
        req: HazopImportRequest,
    ) -> BulkUploadResponse:
        db  = self.db
        now = datetime.utcnow()

        # ── Step 1: Load HAZOP hazard mappings ───────────────────────────────
        # Build a map: hazard_id → list of (function_id, guideword_id)
        hazard_to_combos: Dict[str, List[Tuple[str, str]]] = {}

        async for mapping in db["hazard_mappings"].find(
            {"hazop_study_id": req.source_hazop_study_id}
        ):
            for h_id in mapping.get("hazard_ids", []):
                hazard_to_combos.setdefault(h_id, []).append(
                    (mapping["function_id"], mapping["guideword_id"])
                )

        if not hazard_to_combos:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"No hazard mappings found for HAZOP study '{req.source_hazop_study_id}'. "
                    "Make sure the HAZOP worksheet has been generated."
                ),
            )

        # ── Step 2: Filter to requested hazard_ids (if provided) ─────────────
        target_hazard_ids = set(req.hazard_ids) if req.hazard_ids else set(hazard_to_combos.keys())
        hazard_to_combos  = {k: v for k, v in hazard_to_combos.items() if k in target_hazard_ids}

        if not hazard_to_combos:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="None of the requested hazard IDs appear in HAZOP mappings.",
            )

        # ── Step 3: Pre-fetch functions and guidewords for name resolution ────
        # Mappings store MongoDB _id as function_id/guideword_id — key by _id string
        func_map: Dict[str, dict] = {}
        async for f in db["hazop_functions"].find({"hazop_study_id": req.source_hazop_study_id}):
            func_map[str(f["_id"])] = f

        gw_map: Dict[str, dict] = {}
        async for g in db["hazop_guidewords"].find({"hazop_study_id": req.source_hazop_study_id}):
            gw_map[str(g["_id"])] = g

        # ── Step 4: Load HAZOP hazard documents ───────────────────────────────
        hazop_hazard_docs: Dict[str, dict] = {}
        async for h in db["hazop_hazards"].find(
            {
                "hazop_study_id": req.source_hazop_study_id,
                "hazard_id":      {"$in": list(hazard_to_combos.keys())},
            }
        ):
            hazop_hazard_docs[h["hazard_id"]] = h

        # ── Step 5: Build HARA hazard documents, skip duplicates ─────────────
        docs_to_insert: List[dict] = []
        skipped: List[str] = []

        for h_id, combos in hazard_to_combos.items():
            hazop_doc = hazop_hazard_docs.get(h_id)
            if not hazop_doc:
                logger.warning("HAZOP hazard '%s' referenced in mappings but doc not found — skipping", h_id)
                skipped.append(h_id)
                continue

            source_hazard_object_id = str(hazop_doc["_id"])

            # Duplicate check: don't re-import the same HAZOP hazard doc
            existing = await self.hazard_repo.get_by_source_hazard_object_id(
                req.hara_study_id,
                source_hazard_object_id,
            )
            if existing:
                logger.info("Hazard '%s' already imported — skipping", h_id)
                skipped.append(h_id)
                continue

            # Build F×GW links with resolved names
            links: List[dict] = []
            for func_id, gw_id in combos:
                func = func_map.get(func_id, {})
                gw   = gw_map.get(gw_id, {})
                links.append({
                    "function_id":    func_id,
                    "function_name":  func.get("name") or func.get("function_id") or func_id,
                    "guideword_id":   gw_id,
                    "guideword_name": gw.get("name") or gw.get("guideword_id") or gw_id,
                })

            docs_to_insert.append({
                "project_id":              req.project_id,
                "hara_study_id":           req.hara_study_id,
                "hazard_id":               hazop_doc["hazard_id"],
                "name":                    hazop_doc["name"],
                "description":             hazop_doc.get("description"),
                "severity":                hazop_doc.get("severity", "Medium"),
                "upload_method":           "hazop_import",
                "uploaded_by":             req.uploaded_by,
                "source_hazop_study_id":   req.source_hazop_study_id,
                "source_hazard_object_id": source_hazard_object_id,
                "is_synced":               True,
                "function_guideword_links": links,
                "created_at":              now,
                "updated_at":              now,
            })

        created = await self.hazard_repo.bulk_create(docs_to_insert)

        return BulkUploadResponse(
            data_type="hazards",
            count=len(created),
            items=[
                {
                    "id":       str(c.id),
                    "hazardId": c.hazard_id,
                    "source":   "hazop_import",
                    "fgwLinks": len(c.function_guideword_links),
                }
                for c in created
            ],
            message=(
                f"Imported {len(created)} hazard(s) from HAZOP."
                + (f" Skipped {len(skipped)} duplicate(s)." if skipped else "")
            ),
        )

    # =========================================================================
    # HAZARDS — CRUD
    # =========================================================================

    async def get_hazards_by_study(self, hara_study_id: str) -> List[HaraHazardResponse]:
        docs = await self.hazard_repo.get_by_study(hara_study_id)
        return [self._hazard_to_response(d) for d in docs]

    async def update_hazard(
        self,
        hazard_object_id: str,
        data: HaraHazardUpdate,
    ) -> HaraHazardResponse:
        updated = await self.hazard_repo.update(hazard_object_id, data)
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard not found")
        return self._hazard_to_response(updated)

    async def delete_hazard(self, hazard_object_id: str) -> dict:
        deleted = await self.hazard_repo.delete(hazard_object_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Hazard not found")
        return {"success": True, "message": "Hazard deleted"}