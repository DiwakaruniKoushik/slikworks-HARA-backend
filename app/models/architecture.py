from pydantic import BaseModel, Field, ConfigDict, GetCoreSchemaHandler
from typing import Optional, Any
from datetime import datetime
from bson import ObjectId
from pydantic_core import core_schema


class PyObjectId(ObjectId):
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        def validate(value: Any) -> ObjectId:
            if isinstance(value, ObjectId):
                return value
            if isinstance(value, str):
                if not ObjectId.is_valid(value):
                    raise ValueError(f"Invalid ObjectId: {value}")
                return ObjectId(value)
            raise TypeError(f"ObjectId expected, got {type(value)}")

        return core_schema.union_schema([
            core_schema.is_instance_schema(ObjectId),
            core_schema.no_info_plain_validator_function(validate),
        ])

    @classmethod
    def __get_pydantic_json_schema__(cls, _schema: Any, _handler: Any) -> dict[str, Any]:
        return {"type": "string", "format": "objectid"}


class ArchitectureBase(BaseModel):
    project_id:    str
    hara_study_id: str
    filename:      str
    file_type:     str
    file_size:     int
    uploaded_by:   str
    is_visible:    bool = False

class ArchitectureCreate(ArchitectureBase):
    file_data: str

class ArchitectureUpdate(BaseModel):
    is_visible: Optional[bool] = None
    filename:   Optional[str]  = None

class ArchitectureInDB(ArchitectureBase):
    id:          Optional[PyObjectId] = Field(default=None, alias="_id")
    file_data:   Optional[str]        = None
    uploaded_at: datetime             = Field(default_factory=datetime.utcnow)
    updated_at:  datetime             = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str, PyObjectId: str, datetime: lambda v: v.isoformat()},
    )

class ArchitectureResponse(BaseModel):
    id:            str
    project_id:    str
    hara_study_id: str
    filename:      str
    file_type:     str
    file_size:     int
    uploaded_by:   str
    is_visible:    bool
    uploaded_at:   datetime
    updated_at:    datetime
    file_data:     Optional[str] = None

    model_config = ConfigDict(
        from_attributes=True,
        alias_generator=lambda f: ''.join(
            w.capitalize() if i > 0 else w for i, w in enumerate(f.split('_'))
        ),
        populate_by_name=True,
        by_alias=True,
    )