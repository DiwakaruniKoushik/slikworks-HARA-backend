from fastapi import APIRouter, Depends, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import List

from app.deps import get_db
from app.models.risk_assessment import (
    GenerateAllRequest, 
    GenerateAllResponse,
    RiskAssessmentResponse,
    RiskAssessmentUpdate,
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
    result = await service.generate_all(hara_study_id)
    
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
        metadata={"changeType": "update"},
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