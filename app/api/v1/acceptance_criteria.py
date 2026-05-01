# app/api/v1/acceptance_criteria.py

"""
Acceptance Criteria API — ISO 21448 SOTIF

All AC operations are per risk assessment (not per hazard).

Mount in main.py:
    from app.api.v1 import acceptance_criteria
    app.include_router(acceptance_criteria.router,      prefix="/api/v1",      tags=["statistics"])
    app.include_router(acceptance_criteria.hara_router, prefix="/api/v1/hara", tags=["acceptance-criteria"])
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, ConfigDict, Field

from app.deps import get_db
from app.repos.statistics_repo import StatisticsRepository, SUPPORTED_HAZARD_CATEGORIES
from app.services.acceptance_criteria_service import AcceptanceCriteriaService
from app.utils.webhook_helper import trigger_hara_update_webhook

router      = APIRouter()   # /statistics/baseline
hara_router = APIRouter()   # /hara/{hara_study_id}/...


# =============================================================================
# REQUEST MODELS
# =============================================================================

class GenerateACSingleRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")
    model_config  = ConfigDict(populate_by_name=True)


class UpdateCrashTypeRequest(BaseModel):
    project_id:  str = Field(..., alias="projectId")
    updated_by:  str = Field(..., alias="updatedBy")
    crash_type:  str = Field(..., alias="crashType")
    model_config = ConfigDict(populate_by_name=True)


class UpdateYRequest(BaseModel):
    project_id:  str = Field(..., alias="projectId")
    updated_by:  str = Field(..., alias="updatedBy")
    y:           int = Field(..., ge=1, alias="Y")
    model_config = ConfigDict(populate_by_name=True)


class RegenerateStatementRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")
    model_config  = ConfigDict(populate_by_name=True)
    
class UpdateAlphaRequest(BaseModel):
    project_id:  str   = Field(..., alias="projectId")
    updated_by:  str   = Field(..., alias="updatedBy")
    alpha:       float = Field(..., gt=0, lt=1, alias="alpha")  # e.g. 0.95
    model_config = ConfigDict(populate_by_name=True)


# =============================================================================
# STATISTICS BASELINE (standalone — not under /hara)
# =============================================================================

@router.get(
    "/statistics/baseline",
    summary="Get B, M, A for a vehicle type + hazard category",
    tags=["statistics"],
)
async def get_statistics_baseline(
    vehicle_type:    str = Query(...),
    hazard_category: str = Query(...),
    region:          str = Query(default="USA"),
    db:              AsyncIOMotorDatabase = Depends(get_db),
):
    if hazard_category not in SUPPORTED_HAZARD_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported hazard_category '{hazard_category}'. Supported: {sorted(SUPPORTED_HAZARD_CATEGORIES)}",
        )

    repo     = StatisticsRepository(db)
    baseline = await repo.get_baseline(vehicle_type, hazard_category, region)
    vmt      = await repo.get_vmt(vehicle_type, region)

    if not baseline:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No statistics for vehicle_type='{vehicle_type}', hazard_category='{hazard_category}'",
        )

    return {
        "region":         region,
        "vehicleType":    vehicle_type,
        "hazardCategory": hazard_category,
        "M_km":           vmt["m_km"] if vmt else None,
        "A_total":        baseline["counts"]["total"],
        "A_breakdown":    baseline["counts"],
        "B_km":           baseline.get("b_km"),
        "confidence":     baseline.get("confidence"),
        "confidenceNote": baseline.get("confidence_note"),
        "dataYear":       baseline.get("data_year"),
        "source":         baseline.get("source"),
    }


# =============================================================================
# SINGLE ASSESSMENT — GENERATE AC
# Drawer auto-trigger: suggests crash type if missing, then computes full AC.
# POST /api/v1/hara/{hara_study_id}/risk-assessments/{assessment_id}/generate-ac-single
# =============================================================================

@hara_router.post(
    "/{hara_study_id}/risk-assessments/{assessment_id}/generate-ac-single",
    summary="Generate AC for one assessment (suggests crash type if missing)",
    status_code=status.HTTP_200_OK,
)
async def generate_ac_single(
    hara_study_id: str,
    assessment_id: str,
    data:          GenerateACSingleRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = AcceptanceCriteriaService(db)
    result = await svc.generate_ac_for_single(assessment_id, hara_study_id)

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.requested_by,
        update_type = "acceptance_criteria",
        hara_id     = hara_study_id,
        metadata    = {"changeType": "ac_generated_single", "assessmentId": assessment_id},
    )
    return result

@hara_router.post(
    "/{hara_study_id}/generate-ac-bulk",
    summary="Bulk generate AC for all assessments missing it (backfill)",
    status_code=status.HTTP_200_OK,
)
async def generate_ac_bulk(
    hara_study_id: str,
    data:          GenerateACSingleRequest,   # reuse same request model
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = AcceptanceCriteriaService(db)
    result = await svc.generate_ac_bulk_backfill(hara_study_id)

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.requested_by,
        update_type = "acceptance_criteria",
        hara_id     = hara_study_id,
        metadata    = {"changeType": "ac_bulk_backfill", "generated": result["generated"]},
    )
    return result


# =============================================================================
# SINGLE ASSESSMENT — UPDATE CRASH TYPE
# Recomputes B, AH, T. Marks statement_stale=True.
# PATCH /api/v1/hara/{hara_study_id}/risk-assessments/{assessment_id}/crash-type
# =============================================================================

@hara_router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}/crash-type",
    summary="Update crash type for one assessment (recomputes formula, marks statement stale)",
    status_code=status.HTTP_200_OK,
)
async def update_crash_type(
    hara_study_id: str,
    assessment_id: str,
    data:          UpdateCrashTypeRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = AcceptanceCriteriaService(db)
    result = await svc.update_crash_type(assessment_id, hara_study_id, data.crash_type)

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.updated_by,
        update_type = "acceptance_criteria",
        hara_id     = hara_study_id,
        metadata    = {"changeType": "crash_type_updated", "assessmentId": assessment_id},
    )
    return result


# =============================================================================
# SINGLE ASSESSMENT — UPDATE Y
# Recomputes AH, T. Marks statement_stale=True. Y_system preserved.
# PATCH /api/v1/hara/{hara_study_id}/risk-assessments/{assessment_id}/ac-y
# =============================================================================

@hara_router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}/ac-y",
    summary="Override Y safety margin (recomputes AH and T, marks statement stale)",
    status_code=status.HTTP_200_OK,
)
async def update_ac_y(
    hara_study_id: str,
    assessment_id: str,
    data:          UpdateYRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = AcceptanceCriteriaService(db)
    result = await svc.update_y(assessment_id, hara_study_id, data.y)

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.updated_by,
        update_type = "acceptance_criteria",
        hara_id     = hara_study_id,
        metadata    = {"changeType": "ac_y_updated", "assessmentId": assessment_id},
    )
    return result


@hara_router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}/ac-alpha",
    summary="Update confidence α (recomputes T, marks statement stale)",
    status_code=status.HTTP_200_OK,
)
async def update_ac_alpha(
    hara_study_id: str,
    assessment_id: str,
    data:          UpdateAlphaRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = AcceptanceCriteriaService(db)
    result = await svc.update_alpha(assessment_id, hara_study_id, data.alpha)
 
    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.updated_by,
        update_type = "acceptance_criteria",
        hara_id     = hara_study_id,
        metadata    = {"changeType": "ac_alpha_updated", "assessmentId": assessment_id},
    )
    return result



# =============================================================================
# SINGLE ASSESSMENT — REGENERATE STATEMENT
# Reruns Claude + RAG with current formula values. Clears statement_stale.
# POST /api/v1/hara/{hara_study_id}/risk-assessments/{assessment_id}/regenerate-statement
# =============================================================================

@hara_router.post(
    "/{hara_study_id}/risk-assessments/{assessment_id}/regenerate-statement",
    summary="Regenerate AC statement for one assessment using current formula values",
    status_code=status.HTTP_200_OK,
)
async def regenerate_statement(
    hara_study_id: str,
    assessment_id: str,
    data:          RegenerateStatementRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    svc    = AcceptanceCriteriaService(db)
    result = await svc.regenerate_statement(assessment_id, hara_study_id)

    await trigger_hara_update_webhook(
        project_id  = data.project_id,
        user_email  = data.requested_by,
        update_type = "acceptance_criteria",
        hara_id     = hara_study_id,
        metadata    = {"changeType": "statement_regenerated", "assessmentId": assessment_id},
    )
    return result