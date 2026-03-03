from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional, List
from fastapi import HTTPException, status
from app.repos.architecture_repo import ArchitectureRepository
from app.models.architecture import ArchitectureCreate, ArchitectureUpdate, ArchitectureInDB, ArchitectureResponse


class ArchitectureService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.repo = ArchitectureRepository(db)

    def _to_response(self, architecture: ArchitectureInDB, include_file_data: bool = False) -> ArchitectureResponse:
        data = architecture.model_dump(by_alias=True)
        if "_id" in data:
            data["id"] = str(data.pop("_id"))
        elif "id" in data and not isinstance(data["id"], str):
            data["id"] = str(data["id"])
        if not include_file_data:
            data.pop("file_data", None)
        return ArchitectureResponse(**data)

    async def upload_architecture(self, architecture_data: ArchitectureCreate) -> ArchitectureResponse:
        max_size = 10 * 1024 * 1024
        if architecture_data.file_size > max_size:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File size exceeds 10MB limit")
        architecture = await self.repo.create(architecture_data)
        return self._to_response(architecture, include_file_data=True)

    async def get_architectures_by_study(self, hara_study_id: str, include_file_data: bool = False) -> List[ArchitectureResponse]:
        architectures = await self.repo.get_by_study_id(hara_study_id, include_file_data)
        return [self._to_response(arch, include_file_data) for arch in architectures]

    async def get_architecture(self, architecture_id: str, include_file_data: bool = False) -> ArchitectureResponse:
        architecture = await self.repo.get_by_id(architecture_id, include_file_data)
        if not architecture:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Architecture not found")
        return self._to_response(architecture, include_file_data)

    async def toggle_architecture_visibility(self, architecture_id: str, is_visible: bool) -> ArchitectureResponse:
        if is_visible:
            architecture = await self.repo.get_by_id(architecture_id)
            if not architecture:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Architecture not found")
            all_architectures = await self.repo.get_by_study_id(architecture.hara_study_id)
            for arch in all_architectures:
                if str(arch.id) != architecture_id and arch.is_visible:
                    await self.repo.toggle_visibility(str(arch.id), False)

        updated = await self.repo.toggle_visibility(architecture_id, is_visible)
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Architecture not found")
        return self._to_response(updated)

    async def get_visible_architecture(self, hara_study_id: str) -> Optional[ArchitectureResponse]:
        architecture = await self.repo.get_visible_by_study_id(hara_study_id)
        if not architecture:
            return None
        return self._to_response(architecture, include_file_data=True)

    async def delete_architecture(self, architecture_id: str) -> dict:
        if not await self.repo.delete(architecture_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Architecture not found")
        return {"message": "Architecture deleted successfully"}