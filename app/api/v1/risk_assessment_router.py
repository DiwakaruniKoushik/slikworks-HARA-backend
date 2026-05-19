from http.client import HTTPException

from fastapi import APIRouter, Depends, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import List

from app.deps import get_db
from app.models.risk_assessment import (
    GenerateAllRequest,
    GenerateAllResponse,
    RiskAssessmentResponse,
    RiskAssessmentUpdate,
    AddRiskAssessmentCommentRequest,
    RiskAssessmentCommentInDB,
    SafetyGoalSummary,
    PropagateSafeStateRequest,
    PropagateSafeStateResponse,
    PropagateGoalTextRequest,
    PropagateGoalTextResponse,
)
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.verification_service import VerificationService
from app.models.verification import (
    Stage1VerifyRequest, Stage1VerifyResponse,
    Stage2VerifyRequest, Stage2VerifyResponse,
    Stage3VerifyRequest, Stage3VerifyResponse,
    Stage4VerifyRequest, Stage4VerifyResponse,
)
from app.utils.webhook_helper import trigger_hara_update_webhook

router = APIRouter()


@router.post(
    "/{hara_study_id}/risk-assessments/generate-all",
    response_model=GenerateAllResponse,
    status_code=status.HTTP_200_OK,
)
async def generate_all_risk_assessments(
    hara_study_id: str,
    data:          GenerateAllRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    result  = await service.generate_all(hara_study_id, force=data.force)
    await trigger_hara_update_webhook(
        project_id=data.project_id,
        user_email=data.requested_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "generate_all", "count": result.generated},
    )
    return result


@router.get(
    "/{hara_study_id}/risk-assessments",
    response_model=List[RiskAssessmentResponse],
)
async def get_risk_assessments(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    return await service.get_all(hara_study_id)


# ── Verification pipeline ─────────────────────────────────────────────────────

@router.post(
    "/{hara_study_id}/verify/stage-1",
    response_model=Stage1VerifyResponse,
    status_code=status.HTTP_200_OK,
)
async def verify_stage_1(
    hara_study_id: str,
    data:          Stage1VerifyRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Stage 1 of HARA verification — data integrity sweep.
    Deduplicates hazards / scenarios / assessments, removes orphan rows,
    and fills blank hazardous events with the canonical "No Hazardous Event" text.
    """
    service = VerificationService(db)
    result  = await service.run_stage_1(hara_study_id)
    if result.issues_fixed > 0:
        await trigger_hara_update_webhook(
            project_id=data.project_id,
            user_email=data.requested_by,
            update_type="risk_assessment",
            hara_id=hara_study_id,
            metadata={"changeType": "verify_stage_1", "fixed": result.issues_fixed},
        )
    return result


@router.post(
    "/{hara_study_id}/verify/stage-2",
    response_model=Stage2VerifyResponse,
    status_code=status.HTTP_200_OK,
)
async def verify_stage_2(
    hara_study_id: str,
    data:          Stage2VerifyRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Stage 2 of HARA verification — text quality.
    Expands abbreviations on first use, converts imperial units to metric,
    and fixes grammar in every text field across hazards, scenarios,
    and risk assessments. Stage 1 stub rows are skipped.
    """
    service = VerificationService(db)
    result  = await service.run_stage_2(hara_study_id)
    if result.issues_fixed > 0:
        await trigger_hara_update_webhook(
            project_id=data.project_id,
            user_email=data.requested_by,
            update_type="risk_assessment",
            hara_id=hara_study_id,
            metadata={"changeType": "verify_stage_2", "fixed": result.issues_fixed},
        )
    return result


@router.post(
    "/{hara_study_id}/verify/stage-3",
    response_model=Stage3VerifyResponse,
    status_code=status.HTTP_200_OK,
)
async def verify_stage_3(
    hara_study_id: str,
    data:          Stage3VerifyRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Stage 3 of HARA verification — assumption compliance.
    For every applicable assessment, checks whether it contradicts a project
    assumption. Conservative: only lowers scores when the assumption forces it,
    otherwise rewrites rationales. Marks rows not_applicable when the scenario
    is fundamentally incompatible with an assumption. Recomputes ASIL after
    score changes. Skipped entirely when no assumptions are configured.
    """
    service = VerificationService(db)
    result  = await service.run_stage_3(hara_study_id)
    if result.issues_fixed > 0:
        await trigger_hara_update_webhook(
            project_id=data.project_id,
            user_email=data.requested_by,
            update_type="risk_assessment",
            hara_id=hara_study_id,
            metadata={"changeType": "verify_stage_3", "fixed": result.issues_fixed},
        )
    return result


@router.post(
    "/{hara_study_id}/verify/stage-4",
    response_model=Stage4VerifyResponse,
    status_code=status.HTTP_200_OK,
)
async def verify_stage_4(
    hara_study_id: str,
    data:          Stage4VerifyRequest,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Stage 4 of HARA verification — score consistency.
    Clusters every applicable assessment study-wide by similar hazardous
    event (for severity) and similar scenario (for controllability), then
    pulls every cluster member to the cluster median (tie-break high =
    conservative). ASIL is recomputed when scores change; safety goal /
    safe state cleared on QM downgrade. Rows with null scores are left
    alone — Stage 4 normalizes existing scores, doesn't invent new ones.
    """
    service = VerificationService(db)
    result  = await service.run_stage_4(hara_study_id)
    if result.issues_fixed > 0:
        await trigger_hara_update_webhook(
            project_id=data.project_id,
            user_email=data.requested_by,
            update_type="risk_assessment",
            hara_id=hara_study_id,
            metadata={"changeType": "verify_stage_4", "fixed": result.issues_fixed},
        )
    return result


# ── Safety goal list ──────────────────────────────────────────────────────────

@router.get(
    "/{hara_study_id}/safety-goals",
    response_model=List[SafetyGoalSummary],
    status_code=status.HTTP_200_OK,
)
async def get_safety_goals(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    goals   = await service.repo.get_existing_safety_goals(hara_study_id)
    return [SafetyGoalSummary(**g) for g in goals]


# ── Safe state propagation ────────────────────────────────────────────────────

@router.patch(
    "/{hara_study_id}/safety-goals/{safety_goal_id}/safe-state",
    response_model=PropagateSafeStateResponse,
    status_code=status.HTTP_200_OK,
)
async def propagate_safe_state(
    hara_study_id:  str,
    safety_goal_id: str,
    data:           PropagateSafeStateRequest,
    db:             AsyncIOMotorDatabase = Depends(get_db),
):
    service       = RiskAssessmentService(db)
    updated_count = await service.repo.propagate_safe_state(
        hara_study_id, safety_goal_id, data.safe_state
    )
    await trigger_hara_update_webhook(
        project_id=data.project_id,
        user_email=data.updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={
            "changeType":   "safe_state_propagated",
            "safetyGoalId": safety_goal_id,
            "updatedCount": updated_count,
        },
    )
    return PropagateSafeStateResponse(updated_count=updated_count)


# ── Safety goal text propagation ──────────────────────────────────────────────

@router.patch(
    "/{hara_study_id}/safety-goals/{safety_goal_id}/text",
    response_model=PropagateGoalTextResponse,
    status_code=status.HTTP_200_OK,
)
async def propagate_goal_text(
    hara_study_id:  str,
    safety_goal_id: str,
    data:           PropagateGoalTextRequest,
    db:             AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Updates the safety_goal text on every assessment in the study
    that shares the given safety_goal_id.  Called when the user edits
    an existing goal's wording in the drawer.
    """
    service       = RiskAssessmentService(db)
    updated_count = await service.repo.propagate_safety_goal_text(
        hara_study_id, safety_goal_id, data.new_text
    )
    await trigger_hara_update_webhook(
        project_id=data.project_id,
        user_email=data.updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={
            "changeType":   "goal_text_propagated",
            "safetyGoalId": safety_goal_id,
            "updatedCount": updated_count,
        },
    )
    return PropagateGoalTextResponse(updated_count=updated_count)


# ── Assessment CRUD ───────────────────────────────────────────────────────────

@router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}",
    response_model=RiskAssessmentResponse,
)
async def update_risk_assessment(
    hara_study_id: str,
    assessment_id: str,
    data:          RiskAssessmentUpdate,
    updated_by:    str,
    project_id:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    result  = await service.update(assessment_id, data)
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={
            "changeType": "update",
            "hazardId":   result.hazard_id,
            "scenarioId": result.scenario_id,
        },
    )
    return result

@router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}/mark-changes-reviewed",
    response_model=RiskAssessmentResponse,
    status_code=status.HTTP_200_OK,
)
async def mark_changes_reviewed(
    hara_study_id: str,
    assessment_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    """Mark change_log as reviewed — clears UI highlights for this assessment."""
    service = RiskAssessmentService(db)
    return await service.mark_changes_reviewed(assessment_id)
 


@router.delete(
    "/{hara_study_id}/risk-assessments/{assessment_id}",
    status_code=status.HTTP_200_OK,
)
async def delete_risk_assessment(
    hara_study_id: str,
    assessment_id: str,
    updated_by:    str,
    project_id:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    result  = await service.delete(assessment_id)
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "delete"},
    )
    return result


# ── Comments ──────────────────────────────────────────────────────────────────

@router.post(
    "/{hara_study_id}/risk-assessments/{assessment_id}/comments",
    response_model=RiskAssessmentResponse,
)
async def add_comment(
    hara_study_id: str,
    assessment_id: str,
    data:          AddRiskAssessmentCommentRequest,
    updated_by:    str,
    project_id:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    result  = await service.add_comment(assessment_id, data)
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "comment_add", "assessmentId": assessment_id},
    )
    return result


@router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}/comments",
    response_model=RiskAssessmentResponse,
)
async def update_comments(
    hara_study_id: str,
    assessment_id: str,
    comments:      List[RiskAssessmentCommentInDB],
    updated_by:    str,
    project_id:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = RiskAssessmentService(db)
    result  = await service.update_comments(assessment_id, comments)
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "comment_update", "assessmentId": assessment_id},
    )
    return result


@router.delete(
    "/{hara_study_id}/risk-assessments/{assessment_id}/comments/{comment_id}",
    response_model=RiskAssessmentResponse,
)
async def delete_comment(
    hara_study_id: str,
    assessment_id: str,
    comment_id:    str,
    updated_by:    str,
    project_id:    str,
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service  = RiskAssessmentService(db)
    existing = await service.repo.get_by_id(assessment_id)
    if not existing:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Risk assessment not found")

    all_comments = existing.comments

    def collect_ids(cid: str) -> list:
        children = [c.id for c in all_comments if c.parent_id == cid]
        return [cid] + [desc for child in children for desc in collect_ids(child)]

    ids_to_delete = set(collect_ids(comment_id))
    remaining     = [c for c in all_comments if c.id not in ids_to_delete]
    serialized    = [c.model_dump() for c in remaining]

    result = await service.repo.update_comments(assessment_id, serialized)
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "comment_delete", "assessmentId": assessment_id},
    )
    return service._to_response(result)