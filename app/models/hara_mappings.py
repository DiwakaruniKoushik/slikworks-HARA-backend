# app/models/hara_mappings.py

from pydantic import BaseModel, Field, ConfigDict
from pydantic_core import core_schema
from typing import Optional, List, Dict, Any
from datetime import datetime
from bson import ObjectId


# =============================================================================
# PyObjectId
# =============================================================================

class PyObjectId(ObjectId):
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> core_schema.CoreSchema:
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


_DB_CONFIG = ConfigDict(
    populate_by_name=True,
    arbitrary_types_allowed=True,
    json_encoders={ObjectId: str, PyObjectId: str},
)


# =============================================================================
# HARA MAPPING MODELS
#
# One document per hazard per HARA study.
# Stores the list of operating scenario IDs linked to that hazard,
# and a rationale_map keyed by scenario_id for SOTIF AI rationale.
# Upserted on save — no duplicate hazard mappings per study.
# =============================================================================

class HaraMappingCreate(BaseModel):
    """Request body for creating / upserting a HARA mapping."""
    project_id:             str               = Field(..., alias="projectId")
    hara_study_id:          str               = Field(..., alias="haraStudyId")
    hazard_id:              str               = Field(..., alias="hazardId")
    operating_scenario_ids: List[str]         = Field(..., alias="operatingScenarioIds")
    updated_by:             str               = Field(..., alias="updatedBy")
    # Rationale per scenario — populated by SOTIF AI suggest, empty for ISO 26262 / manual.
    # Server merges with existing: incoming takes priority, entries for removed OSes are pruned.
    rationale_map:          Optional[Dict[str, str]] = Field(default=None, alias="rationaleMap")

    model_config = ConfigDict(populate_by_name=True)


class HaraMappingInDB(BaseModel):
    id:                     Optional[PyObjectId]         = Field(default=None, alias="_id")
    project_id:             str
    hara_study_id:          str
    hazard_id:              str
    operating_scenario_ids: List[str]                    = Field(default_factory=list)
    rationale_map:          Optional[Dict[str, str]]     = Field(default_factory=dict)
    created_at:             datetime                     = Field(default_factory=datetime.utcnow)
    updated_at:             datetime                     = Field(default_factory=datetime.utcnow)
    updated_by:             Optional[str]                = None

    model_config = _DB_CONFIG


class HaraMappingResponse(BaseModel):
    id:                     str
    project_id:             str               = Field(..., serialization_alias="projectId")
    hara_study_id:          str               = Field(..., serialization_alias="haraStudyId")
    hazard_id:              str               = Field(..., serialization_alias="hazardId")
    operating_scenario_ids: List[str]         = Field(..., serialization_alias="operatingScenarioIds")
    rationale_map:          Dict[str, str]    = Field(default_factory=dict, serialization_alias="rationaleMap")
    updated_by:             Optional[str]     = Field(None, serialization_alias="updatedBy")
    created_at:             datetime          = Field(..., serialization_alias="createdAt")
    updated_at:             datetime          = Field(..., serialization_alias="updatedAt")

    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )


class HaraMappingsBulkResponse(BaseModel):
    """All mappings for a study, returned as a list for O(1) frontend lookup."""
    hara_study_id: str               = Field(..., serialization_alias="haraStudyId")
    mappings:      List[HaraMappingResponse]

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )