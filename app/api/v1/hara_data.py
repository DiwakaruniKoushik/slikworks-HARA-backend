# app/api/v1/hara_data.py

"""
HARA Data API — Operating Scenarios + Hazards

Mount prefix (in main.py):
    app.include_router(hara_data.router, prefix="/api/v1/hara", tags=["hara-data"])
"""

import base64

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from typing import List
from pydantic import BaseModel, Field, ConfigDict

from app.deps import get_db
from app.models.hara_data import (
    BulkUploadResponse,
    HaraHazardResponse,
    HaraHazardUpdate,
    HazopImportRequest,
    OperatingScenarioCreate,
    OperatingScenarioResponse,
    OperatingScenarioUpdate,
)
from app.services.hara_data_service import HaraDataService
from app.utils.webhook_helper import trigger_hara_update_webhook
from app.services.hara_image_processor import HaraImageProcessor
from app.utils.hara_invalidate import invalidate_verification
router = APIRouter()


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


async def _webhook(
    project_id: str,
    user_email: str,
    hara_study_id: str,
    update_type: str = "data_setup",
    metadata: dict | None = None,
):
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=user_email,
        update_type=update_type,
        hara_id=hara_study_id,
        metadata=metadata,
    )


# =============================================================================
# OPERATING SCENARIOS — MANUAL UPLOAD
# =============================================================================

class OsManualRequest(BaseModel):
    project_id:  str                         = Field(..., alias="projectId")
    uploaded_by: str                         = Field(..., alias="uploadedBy")
    scenarios:   List[OperatingScenarioCreate]
    model_config = ConfigDict(populate_by_name=True)


@router.post(
    "/{hara_study_id}/operating-scenarios/manual",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Manually add operating scenarios",
)
async def create_scenarios_manual(
    hara_study_id: str,
    data:          OsManualRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = HaraDataService(db)
    result = await svc.create_scenarios_bulk(
        items=data.scenarios, upload_method="manual",
        uploaded_by=data.uploaded_by, project_id=data.project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(data.uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(data.project_id, user_email, hara_study_id,
                   metadata={"changeType": "operating_scenario_add", "count": result.count})
    return result


# =============================================================================
# OPERATING SCENARIOS — EXCEL UPLOAD
# =============================================================================

@router.post(
    "/{hara_study_id}/operating-scenarios/excel",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload operating scenarios from Excel",
)
async def create_scenarios_excel(
    hara_study_id: str,
    project_id:    str        = Form(...),
    uploaded_by:   str        = Form(...),
    file:          UploadFile = File(...),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File must be an Excel file (.xlsx or .xls)")

    svc       = HaraDataService(db)
    raw_bytes = await file.read()
    items     = await svc.parse_scenarios_excel(raw_bytes)
    result    = await svc.create_scenarios_bulk(
        items=items, upload_method="excel",
        uploaded_by=uploaded_by, project_id=project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(project_id, user_email, hara_study_id,
                   metadata={"changeType": "operating_scenario_add", "count": result.count})
    return result


# =============================================================================
# OPERATING SCENARIOS — IMAGE / OCR UPLOAD (Issue 5)
#
# Accepts an image file containing a table of operating scenarios.
# Uses the same ImageProcessor + ExcelProcessor pattern as HAZOP.
# Returns the same BulkUploadResponse as the Excel endpoint.
# =============================================================================

@router.post(
    "/{hara_study_id}/operating-scenarios/image",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload operating scenarios from an image via OCR",
    description=(
        "Upload a photograph or scan of an operating scenarios table. "
        "OCR is used to extract rows. The image should contain the same "
        "columns as the Excel format: operating_scenario_id, type, scenario, "
        "exposure (E0-E4), exposure_rationale. Image column is not extracted."
    ),
)
async def create_scenarios_image(
    hara_study_id: str,
    project_id:    str        = Form(...),
    uploaded_by:   str        = Form(...),
    file:          UploadFile = File(...),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_b64 = base64.b64encode(await file.read()).decode("utf-8")
    validated  = await HaraImageProcessor().process_image(image_b64, file.content_type, hara_study_id)

    svc    = HaraDataService(db)
    result = await svc.create_scenarios_bulk(
        items=validated, upload_method="image",
        uploaded_by=uploaded_by, project_id=project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(project_id, user_email, hara_study_id,
        metadata={"changeType": "operating_scenario_add", "count": result.count})
    return result
    
# =============================================================================
# OPERATING SCENARIOS — IMPORT FROM SCENARIO GENERATION MODULE
# =============================================================================

class OsImportFromBatchRequest(BaseModel):
    project_id: str = Field(..., alias="projectId")
    uploaded_by: str = Field(..., alias="uploadedBy")
    scenarios: List[OperatingScenarioCreate]
    source_batch_id: str = Field(..., alias="sourceBatchId")
    source_type: str = Field(..., alias="sourceType")  # "excel" | "video"
    model_config = ConfigDict(populate_by_name=True)


@router.post(
    "/{hara_study_id}/operating-scenarios/import-from-batch",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Import operating scenarios from a Scenario Generation batch",
)
async def import_scenarios_from_batch(
    hara_study_id: str,
    data: OsImportFromBatchRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Bulk import scenarios from an Operating Scenario batch (Excel or Video).
    
    Each scenario carries its media reference:
    - Excel batches: `image` field (SVG URL from the OS backend)
    - Video batches: `chunk_video_key` field (R2 key for inline playback)
    
    This is a one-time additive copy — no persistent link to the source batch.
    """
    svc = HaraDataService(db)
    result = await svc.create_scenarios_bulk(
        items=data.scenarios,
        upload_method="scenario_import",
        uploaded_by=data.uploaded_by,
        project_id=data.project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(data.uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(
        data.project_id, user_email, hara_study_id,
        metadata={
            "changeType": "operating_scenario_import",
            "sourceBatchId": data.source_batch_id,
            "sourceType": data.source_type,
            "count": result.count,
        },
    )
    return result


# =============================================================================
# LIFECYCLE / TASKS (ISO 12100)
#
# Stored in the SAME operating-scenarios collection (Task Type → type, Task →
# scenario, plus frequency F1/F2). Read / update / delete reuse the
# /operating-scenarios endpoints below — only creation differs.
# =============================================================================

class LifecycleManualRequest(BaseModel):
    project_id:  str                          = Field(..., alias="projectId")
    uploaded_by: str                          = Field(..., alias="uploadedBy")
    tasks:       List[OperatingScenarioCreate]
    model_config = ConfigDict(populate_by_name=True)


@router.post(
    "/{hara_study_id}/lifecycle-tasks/manual",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Manually add ISO 12100 lifecycle tasks (also used for JSON upload)",
)
async def create_lifecycle_tasks_manual(
    hara_study_id: str,
    data:          LifecycleManualRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = HaraDataService(db)
    result = await svc.create_scenarios_bulk(
        items=data.tasks, upload_method="manual",
        uploaded_by=data.uploaded_by, project_id=data.project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(data.uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(data.project_id, user_email, hara_study_id,
                   metadata={"changeType": "lifecycle_task_add", "count": result.count})
    return result


@router.post(
    "/{hara_study_id}/lifecycle-tasks/excel",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload ISO 12100 lifecycle tasks from Excel",
)
async def create_lifecycle_tasks_excel(
    hara_study_id: str,
    project_id:    str        = Form(...),
    uploaded_by:   str        = Form(...),
    file:          UploadFile = File(...),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File must be an Excel file (.xlsx or .xls)")
    svc    = HaraDataService(db)
    items  = await svc.parse_lifecycle_tasks_excel(await file.read())
    result = await svc.create_scenarios_bulk(
        items=items, upload_method="lifecycle_excel",
        uploaded_by=uploaded_by, project_id=project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(project_id, user_email, hara_study_id,
                   metadata={"changeType": "lifecycle_task_add", "count": result.count})
    return result


@router.post(
    "/{hara_study_id}/lifecycle-tasks/image",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload ISO 12100 lifecycle tasks from an image or PDF",
)
async def create_lifecycle_tasks_image(
    hara_study_id: str,
    project_id:    str        = Form(...),
    uploaded_by:   str        = Form(...),
    file:          UploadFile = File(...),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    ctype = file.content_type or ""
    if not (ctype.startswith("image/") or ctype == "application/pdf"):
        raise HTTPException(status_code=400, detail="File must be an image or a PDF")
    file_b64  = base64.b64encode(await file.read()).decode("utf-8")
    validated = await HaraImageProcessor().process_lifecycle_image(file_b64, ctype, hara_study_id)
    svc    = HaraDataService(db)
    result = await svc.create_scenarios_bulk(
        items=validated, upload_method="lifecycle_image",
        uploaded_by=uploaded_by, project_id=project_id,
        hara_study_id=hara_study_id,
    )
    user_email = await _get_user_email(uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(project_id, user_email, hara_study_id,
                   metadata={"changeType": "lifecycle_task_add", "count": result.count})
    return result


# =============================================================================
# OPERATING SCENARIOS — READ / UPDATE / DELETE
# =============================================================================

@router.get(
    "/{hara_study_id}/operating-scenarios",
    response_model=List[OperatingScenarioResponse],
    summary="Get all operating scenarios for a HARA study",
)
async def get_scenarios(hara_study_id: str, db: AsyncIOMotorDatabase = Depends(get_db)):
    return await HaraDataService(db).get_scenarios_by_study(hara_study_id)


@router.patch(
    "/{hara_study_id}/operating-scenarios/{scenario_id}",
    response_model=OperatingScenarioResponse,
    summary="Update an operating scenario",
)
async def update_scenario(
    hara_study_id: str,
    scenario_id:   str,
    data:          OperatingScenarioUpdate,
    updated_by:    str                  = Query(default="system"),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    from app.repos.risk_assessment_repo import RiskAssessmentRepository
 
    svc    = HaraDataService(db)
    doc    = await svc.os_repo.get_by_id(scenario_id)
    result = await svc.update_scenario(scenario_id, data)
 
    # If exposure changed, recompute ASIL on all linked risk assessments
    if data.exposure is not None and doc:
        ra_repo = RiskAssessmentRepository(db)
        updated_count = await ra_repo.recompute_asil_for_scenario(
            hara_study_id=hara_study_id,
            scenario_id=scenario_id,
            new_exposure=data.exposure,
        )
        if updated_count > 0:
            import logging
            logging.getLogger(__name__).info(
                f"[ASIL] Recomputed ASIL for {updated_count} assessment(s) "
                f"after exposure change on scenario {scenario_id} → {data.exposure}"
            )
    await invalidate_verification(db, hara_study_id)
    if doc:
        await _webhook(doc.project_id, updated_by, hara_study_id,
                       metadata={"changeType": "operating_scenario_edit", "scenarioId": scenario_id})
    return result

@router.delete(
    "/{hara_study_id}/operating-scenarios/seeded",
    summary="Delete all seeded operating scenarios for a study",
)
async def delete_seeded_scenarios(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    result = await db.hara_operating_scenarios.delete_many({
        "hara_study_id": hara_study_id,
        "upload_method": "manual",
    })
    await invalidate_verification(db, hara_study_id)
    return {"deleted": result.deleted_count}

@router.delete(
    "/{hara_study_id}/operating-scenarios/{scenario_id}",
    summary="Delete an operating scenario",
)
async def delete_scenario(
    hara_study_id: str,
    scenario_id:   str,
    updated_by:    str                  = Query(default="system"),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = HaraDataService(db)
    doc    = await svc.os_repo.get_by_id(scenario_id)
    result = await svc.delete_scenario(scenario_id, hara_study_id)
    await invalidate_verification(db, hara_study_id)
    if doc:
        await _webhook(doc.project_id, updated_by, hara_study_id,
                       metadata={"changeType": "operating_scenario_delete", "scenarioId": scenario_id})
    return result


# =============================================================================
# HAZARDS — HAZOP IMPORT
# =============================================================================

@router.post(
    "/{hara_study_id}/hazards/from-hazop",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Import hazards from a HAZOP study",
)
async def import_hazards_from_hazop(
    hara_study_id: str,
    data:          HazopImportRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    if data.hara_study_id != hara_study_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="hara_study_id in URL and body do not match")

    svc    = HaraDataService(db)
    result = await svc.import_hazards_from_hazop(data)

    user_email = await _get_user_email(data.uploaded_by, db)
    await invalidate_verification(db, hara_study_id)
    await _webhook(data.project_id, user_email, hara_study_id,
                   metadata={"changeType": "hazard_hazop_import", "sourceHazopStudyId": data.source_hazop_study_id, "count": result.count})
    return result


# =============================================================================
# HAZARDS — AVAILABLE FROM HAZOP (picker UI)
# =============================================================================

@router.get(
    "/{hara_study_id}/hazards/available-from-hazop/{hazop_study_id}",
    summary="List HAZOP hazards not yet imported into this HARA study",
)
async def list_available_hazop_hazards(
    hara_study_id:  str,
    hazop_study_id: str,
    db:             AsyncIOMotorDatabase = Depends(get_db),
):
    hazard_to_combos: dict = {}
    async for mapping in db["hazard_mappings"].find({"hazop_study_id": hazop_study_id}):
        for h_id in mapping.get("hazard_ids", []):
            hazard_to_combos.setdefault(h_id, []).append(
                (mapping["function_id"], mapping["guideword_id"])
            )

    if not hazard_to_combos:
        return {"hazards": [], "total": 0}

    func_map = {}
    async for f in db["hazop_functions"].find({"hazop_study_id": hazop_study_id}):
        func_map[str(f["_id"])] = f

    gw_map = {}
    async for g in db["hazop_guidewords"].find({"hazop_study_id": hazop_study_id}):
        gw_map[str(g["_id"])] = g

    hazop_docs = {}
    async for h in db["hazop_hazards"].find({
        "hazop_study_id": hazop_study_id,
        "hazard_id": {"$in": list(hazard_to_combos.keys())},
    }):
        hazop_docs[h["hazard_id"]] = h

    already_imported = set()
    async for imported in db["hara_hazards"].find(
        {"hara_study_id": hara_study_id, "source_hazop_study_id": hazop_study_id}
    ):
        already_imported.add(imported.get("source_hazard_object_id"))

    available = []
    for h_id, combos in hazard_to_combos.items():
        doc = hazop_docs.get(h_id)
        if not doc or str(doc["_id"]) in already_imported:
            continue

        links = [
            {
                "functionId":    fid,
                "functionName":  func_map.get(fid, {}).get("name") or func_map.get(fid, {}).get("function_id") or fid,
                "guidewordId":   gid,
                "guidewordName": gw_map.get(gid, {}).get("name") or gw_map.get(gid, {}).get("guideword_id") or gid,
            }
            for fid, gid in combos
        ]

        available.append({
            "hazardObjectId":         str(doc["_id"]),
            "hazardId":               doc["hazard_id"],
            "name":                   doc["name"],
            "description":            doc.get("description"),
            "severity":               doc.get("severity", "Medium"),
            "functionGuidewordLinks": links,
        })

    return {"hazards": available, "total": len(available)}


# =============================================================================
# HAZARDS — READ / UPDATE / DELETE
# =============================================================================

@router.get(
    "/{hara_study_id}/hazards",
    response_model=List[HaraHazardResponse],
    summary="Get all hazards for a HARA study",
)
async def get_hazards(hara_study_id: str, db: AsyncIOMotorDatabase = Depends(get_db)):
    return await HaraDataService(db).get_hazards_by_study(hara_study_id)


@router.patch(
    "/{hara_study_id}/hazards/{hazard_object_id}",
    response_model=HaraHazardResponse,
    summary="Update a hazard",
)
async def update_hazard(
    hara_study_id:    str,
    hazard_object_id: str,
    data:             HaraHazardUpdate,
    updated_by:       str                  = Query(default="system"),
    db:               AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = HaraDataService(db)
    result = await svc.update_hazard(hazard_object_id, data)
    await invalidate_verification(db, hara_study_id)
    await _webhook(result.project_id, updated_by, hara_study_id,
                   metadata={"changeType": "hazard_edit", "hazardId": hazard_object_id})
    return result


@router.delete(
    "/{hara_study_id}/hazards/{hazard_object_id}",
    summary="Delete a hazard",
)
async def delete_hazard(
    hara_study_id:    str,
    hazard_object_id: str,
    updated_by:       str                  = Query(default="system"),
    db:               AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = HaraDataService(db)
    doc    = await svc.hazard_repo.get_by_id(hazard_object_id)
    result = await svc.delete_hazard(hazard_object_id, hara_study_id)
    await invalidate_verification(db, hara_study_id)
    if doc:
        await _webhook(doc.project_id, updated_by, hara_study_id,
                       metadata={"changeType": "hazard_delete", "hazardId": hazard_object_id})
    return result


