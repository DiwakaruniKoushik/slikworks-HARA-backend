# app/models/hara_data.py

from pydantic import BaseModel, Field, ConfigDict
from pydantic_core import core_schema
from typing import Optional, List, Literal, Any
from datetime import datetime
from bson import ObjectId


# =============================================================================
# PyObjectId — Pydantic v2 compatible wrapper around bson.ObjectId
# =============================================================================

class PyObjectId(ObjectId):
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: Any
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


# =============================================================================
# Constants / Aliases
# =============================================================================

# ISO 26262 exposure levels for operating scenarios
ExposureLevel = Literal["E0", "E1", "E2", "E3", "E4"]

# ISO 12100 frequency/duration of exposure for lifecycle tasks
FrequencyLevel = Literal["F1", "F2"]

# How the record entered the system
UploadMethod = Literal["manual", "excel", "hazop_import", "image", "scenario_import", "lifecycle_excel", "lifecycle_image"]

_DB_CONFIG = ConfigDict(
    populate_by_name=True,
    arbitrary_types_allowed=True,
    json_encoders={ObjectId: str, PyObjectId: str},
)

_RESPONSE_CONFIG = ConfigDict(
    populate_by_name=True,
    from_attributes=True,
)


# =============================================================================
# OPERATING SCENARIO MODELS
#
# Excel columns (required):
#   operating_scenario_id | type | scenario | exposure | exposure_rationale
# Optional column:
#   image (base64 or URL)
# =============================================================================

class OperatingScenarioCreate(BaseModel):
    operating_scenario_id: str            = Field(..., alias="operatingScenarioId")
    type:                  str            # ISO 12100: reused as "Task Type"
    scenario:              str            # ISO 12100: reused as "Task"
    # ISO 26262 / SOTIF exposure — Optional so ISO 12100 lifecycle tasks (which
    # use frequency instead) can omit it. Presence is enforced per study_type at
    # the service/route layer for iso26262/sotif (see create_scenarios_bulk).
    exposure:              Optional[ExposureLevel] = None
    exposure_rationale:    Optional[str]  = Field(None, alias="exposureRationale")
    # ISO 12100 lifecycle/task fields (only frequency is genuinely new)
    frequency:             Optional[FrequencyLevel] = None
    frequency_rationale:   Optional[str]  = Field(None, alias="frequencyRationale")
    image:                 Optional[str]  = None
    source_batch_id:    Optional[str]  = Field(None, alias="sourceBatchId")
    source_type:        Optional[str]  = Field(None, alias="sourceType")
    chunk_video_key:    Optional[str]  = Field(None, alias="chunkVideoKey")
    chunk_video_keys:   Optional[list] = Field(None, alias="chunkVideoKeys")  # NEW
    model_config = ConfigDict(populate_by_name=True)

class OperatingScenarioBase(OperatingScenarioCreate):
    """Full scenario with study context."""
    project_id:    str
    hara_study_id: str


class OperatingScenarioUpdate(BaseModel):
    operating_scenario_id: Optional[str]          = Field(None, alias="operatingScenarioId")
    type:                  Optional[str]           = None
    scenario:              Optional[str]           = None
    exposure:              Optional[ExposureLevel] = None
    exposure_rationale:    Optional[str]           = Field(None, alias="exposureRationale")
    frequency:             Optional[FrequencyLevel] = None
    frequency_rationale:   Optional[str]           = Field(None, alias="frequencyRationale")
    image:                 Optional[str]           = None
    model_config = ConfigDict(populate_by_name=True)


class OperatingScenarioInDB(OperatingScenarioBase):
    id:            Optional[PyObjectId] = Field(default=None, alias="_id")
    upload_method: UploadMethod         = "manual"
    uploaded_by:   Optional[str]        = None
    created_at:    datetime             = Field(default_factory=datetime.utcnow)
    updated_at:    datetime             = Field(default_factory=datetime.utcnow)
    model_config   = _DB_CONFIG


class OperatingScenarioResponse(BaseModel):
    id:                    str
    project_id:            str            = Field(..., serialization_alias="projectId")
    hara_study_id:         str            = Field(..., serialization_alias="haraStudyId")
    operating_scenario_id: str            = Field(..., serialization_alias="operatingScenarioId")
    type:                  str
    scenario:              str
    exposure:              Optional[str]  = None
    exposure_rationale:    Optional[str]  = Field(None, serialization_alias="exposureRationale")
    frequency:             Optional[str]  = None
    frequency_rationale:   Optional[str]  = Field(None, serialization_alias="frequencyRationale")
    image:                 Optional[str]  = None
    upload_method:         str            = Field(..., serialization_alias="uploadMethod")
    uploaded_by:           Optional[str]  = Field(None, serialization_alias="uploadedBy")
    created_at:            datetime       = Field(..., serialization_alias="createdAt")
    updated_at:            datetime       = Field(..., serialization_alias="updatedAt")
    source_batch_id: Optional[str] = Field(None, serialization_alias="sourceBatchId")
    source_type: Optional[str] = Field(None, serialization_alias="sourceType")
    chunk_video_key: Optional[str] = Field(None, serialization_alias="chunkVideoKey")
    chunk_video_keys: Optional[list] = Field(None, serialization_alias="chunkVideoKeys")
    
    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )


# =============================================================================
# HAZOP FUNCTION × GUIDEWORD LINKAGE
#
# Embedded inside HaraHazardResponse so the frontend knows which HAZOP
# combinations this hazard is associated with — loaded upfront.
# =============================================================================

class FunctionGuidewordLink(BaseModel):
    """A single Function × Guideword combination from HAZOP."""
    function_id:    str  = Field(..., serialization_alias="functionId")
    function_name:  str  = Field(..., serialization_alias="functionName")
    guideword_id:   str  = Field(..., serialization_alias="guidewordId")
    guideword_name: str  = Field(..., serialization_alias="guidewordName")

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )


# =============================================================================
# HARA HAZARD MODELS
#
# Hazards can be:
#   1. Linked from HAZOP (upload_method = "hazop_import")
#      — snapshot copy with source traceability fields
#   2. Added manually (upload_method = "manual")
#      — standalone, no HAZOP linkage
# =============================================================================

class HaraHazardBase(BaseModel):
    """Base hazard fields — populated only via HAZOP import."""
    hazard_id:   str           = Field(..., alias="hazardId")
    name:        str
    description: Optional[str] = None
    severity:    Optional[str] = "Medium"
    project_id:    str
    hara_study_id: str
    model_config = ConfigDict(populate_by_name=True)
    project_id:    str
    hara_study_id: str


class HaraHazardUpdate(BaseModel):
    hazard_id:   Optional[str] = Field(None, alias="hazardId")
    name:        Optional[str] = None
    description: Optional[str] = None
    severity:    Optional[str] = None
    model_config = ConfigDict(populate_by_name=True)


class HaraHazardInDB(HaraHazardBase):
    id:            Optional[PyObjectId] = Field(default=None, alias="_id")
    upload_method: UploadMethod         = "manual"
    uploaded_by:   Optional[str]        = None

    # HAZOP traceability (populated only for hazop_import)
    source_hazop_study_id:  Optional[str] = None   # which HAZOP study it came from
    source_hazard_object_id: Optional[str] = None  # MongoDB _id of the HAZOP hazard doc
    is_synced:              bool          = True    # False = source was updated after import

    # Resolved at import time: list of F×GW combos this hazard appeared in
    # Stored as plain dicts to avoid nested ObjectId issues in MongoDB
    function_guideword_links: List[dict]  = Field(default_factory=list)

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    model_config = _DB_CONFIG


class HaraHazardResponse(BaseModel):
    id:                      str
    project_id:              str                       = Field(..., serialization_alias="projectId")
    hara_study_id:           str                       = Field(..., serialization_alias="haraStudyId")
    hazard_id:               str                       = Field(..., serialization_alias="hazardId")
    name:                    str
    description:             Optional[str]             = None
    severity:                Optional[str]             = None
    upload_method:           str                       = Field(..., serialization_alias="uploadMethod")
    uploaded_by:             Optional[str]             = Field(None, serialization_alias="uploadedBy")

    # HAZOP traceability
    source_hazop_study_id:   Optional[str]             = Field(None, serialization_alias="sourceHazopStudyId")
    source_hazard_object_id: Optional[str]             = Field(None, serialization_alias="sourceHazardObjectId")
    is_synced:               bool                      = Field(True, serialization_alias="isSynced")

    # F×GW combos — loaded upfront
    function_guideword_links: List[FunctionGuidewordLink] = Field(
        default_factory=list,
        serialization_alias="functionGuidewordLinks",
    )

    created_at: datetime = Field(..., serialization_alias="createdAt")
    updated_at: datetime = Field(..., serialization_alias="updatedAt")

    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )


# =============================================================================
# HAZOP IMPORT REQUEST
# =============================================================================

class HazopImportRequest(BaseModel):
    """
    Request body for POST /hazards/from-hazop.

    The caller specifies which HAZOP study to pull from.
    Optionally filter to specific hazard IDs; omit to import all hazards
    that appear in at least one mapping.
    """
    project_id:            str                  = Field(..., alias="projectId")
    hara_study_id:         str                  = Field(..., alias="haraStudyId")
    source_hazop_study_id: str                  = Field(..., alias="sourceHazopStudyId")
    hazard_ids:            Optional[List[str]]  = Field(
        None,
        alias="hazardIds",
        description="If omitted, imports ALL hazards found in HAZOP mappings.",
    )
    uploaded_by:           str                  = Field(..., alias="uploadedBy")

    model_config = ConfigDict(populate_by_name=True)


# =============================================================================
# BULK UPLOAD RESPONSE  (reused for both entity types)
# =============================================================================

class BulkUploadResponse(BaseModel):
    success:   bool       = True
    data_type: str        = Field(..., serialization_alias="dataType")
    count:     int
    items:     List[dict]
    message:   str        = "Upload successful"

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )