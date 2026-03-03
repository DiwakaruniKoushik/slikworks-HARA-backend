from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import List, Optional
import base64
from app.deps import get_db
from app.services.architecture_service import ArchitectureService
from app.models.architecture import (
    ArchitectureCreate,
    ArchitectureResponse
)
from app.utils.webhook_helper import trigger_hara_update_webhook

router = APIRouter()

@router.post("/upload", response_model=ArchitectureResponse, status_code = status.HTTP_201_CREATED)
async def upload_architecture(
    project_id:     str                  = Form(...),
    hara_study_id:  str                  = Form(...),
    uploaded_by:    str                  = Form(...),
    file:           UploadFile           = File(...),
    db:             AsyncIOMotorDatabase = Depends(get_db)
):
    
    file_content = await file.read()
    file_data_base64 = base64.b64encode(file_content).decode('utf-8')
    
    architecture_data = ArchitectureCreate(
        project_id = project_id,
        hara_study_id = hara_study_id,
        filename = file.filename,
        file_type = file.content_type,
        file_size = len(file_content),
        uploaded_by = uploaded_by,
        file_data = file_data_base64,
        is_visible = False
    )
    
    service = ArchitectureService(db)
    result = await service.upload_architecture(architecture_data)
    
    await trigger_hara_update_webhook(
        project_id = project_id, 
        user_email = uploaded_by,
        update_type = "architecture",
        hara_id = hara_study_id
    )

    return result
    

@router.get("/study/{hara_study_id}", response_model = List[ArchitectureResponse])
async def get_study_architectures(
    hara_study_id: str,
    include_file_data: bool = False,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = ArchitectureService(db)
    
    return await service.get_architectures_by_study(hara_study_id, include_file_data)

@router.get("/{architecture_id}", response_model = ArchitectureResponse)
async def get_architecture(
    architecture_id: str,
    include_file_data: bool = True,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = ArchitectureService(db)
    
    return await service.get_architecture(architecture_id, include_file_data)

@router.patch("/{architecture_id}/visibility", response_model = ArchitectureResponse)
async def toggle_architecture_visibility(
    architecture_id: str,
    is_visible: bool,
    db: AsyncIOMotorDatabase = Depends(get_db)
):
    service = ArchitectureService(db)
    result = await service.toggle_architecture_visibility(architecture_id, is_visible)
    
    architecture = await service.repo.get_by_id(architecture_id)
    
    if architecture:
        await trigger_hara_update_webhook(
            project_id   = architecture.project_id,
            user_email   = "system",
            update_type  = "architecture",
            hara_id      = architecture.hara_study_id
        )
        
    return result

@router.get("/study/{hara_study_id}/visible", response_model=Optional[ArchitectureResponse])
async def get_visible_architecture(
    hara_study_id: str,
    db:            AsyncIOMotorDatabase = Depends(get_db)
):
    service = ArchitectureService(db)
    return await service.get_visible_architecture(hara_study_id)


@router.delete("/{architecture_id}")
async def delete_architecture(
    architecture_id: str,
    db:              AsyncIOMotorDatabase = Depends(get_db)
):
    service      = ArchitectureService(db)
    architecture = await service.repo.get_by_id(architecture_id)
    project_id   = architecture.project_id if architecture else None

    result = await service.delete_architecture(architecture_id)

    if project_id:
        await trigger_hara_update_webhook(
            project_id  = project_id,
            user_email  = "system",
            update_type = "architecture",
            hara_id     = architecture.hara_study_id
        )

    return result