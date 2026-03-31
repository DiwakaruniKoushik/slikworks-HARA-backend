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
)
from app.services.risk_assessment_service import RiskAssessmentService
from app.utils.webhook_helper import trigger_hara_update_webhook

router = APIRouter()

@router.post("/{hara_study_id}/risk-assessments/generate-all",
             response_model=GenerateAllResponse,
             status_code=status.HTTP_200_OK)
async def generate_all_risk_assessments(
    hara_study_id: str,
    data: GenerateAllRequest,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = RiskAssessmentService(db)
    result = await service.generate_all(hara_study_id, force = data.force)
    
    await trigger_hara_update_webhook(
        project_id=data.project_id, 
        user_email = data.requested_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "generate_all", "count": result.generated},
    )
    
    return result

@router.get("/{hara_study_id}/risk-assessments",
            response_model=List[RiskAssessmentResponse])
async def get_risk_assessments(
    hara_study_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = RiskAssessmentService(db)
    return await service.get_all(hara_study_id)


@router.patch(
    "/{hara_study_id}/risk-assessments/{assessment_id}",
    response_model=RiskAssessmentResponse
)
async def update_risk_assessment(
    hara_study_id: str,
    assessment_id: str,
    data: RiskAssessmentUpdate,
    updated_by: str,
    project_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = RiskAssessmentService(db)
    result = await service.update(assessment_id, data)
    
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "update",
                  "hazardId": result.hazard_id,
                  "scenarioId": result.scenario_id,
                  },
    )
    
    return result

@router.delete(
    "/{hara_study_id}/risk-assessments/{assessment_id}",
    status_code=status.HTTP_200_OK,
)
async def delete_risk_assessment(
    hara_study_id: str,
    assessment_id: str,
    updated_by: str,
    project_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = RiskAssessmentService(db)
    result = await service.delete(assessment_id)
    
    await trigger_hara_update_webhook(
        project_id=project_id,
        user_email=updated_by,
        update_type="risk_assessment",
        hara_id=hara_study_id,
        metadata={"changeType": "delete"},
    )
    
    return result

@router.post(
    "/{hara_study_id}/risk-assessments/{assessment_id}/comments",
    response_model = RiskAssessmentResponse
)
async def add_comment(
    hara_study_id: str,
    assessment_id: str,
    data: AddRiskAssessmentCommentRequest,
    updated_by: str,
    project_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = RiskAssessmentService(db)
    result = await service.add_comment(assessment_id, data)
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
    response_model = RiskAssessmentResponse
)
async def add_comment(
    hara_study_id: str,
    assessment_id: str,
    comments: List[RiskAssessmentCommentInDB],
    updated_by: str,
    project_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = RiskAssessmentService(db)
    result = await service.update_comments(assessment_id, comments)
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

    # Collect comment + all its descendants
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
