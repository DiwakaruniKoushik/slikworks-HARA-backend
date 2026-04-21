from pydantic import BaseModel, Field, ConfigDict
from pydantic_core import core_schema
from typing import Optional, Any, List
from datetime import datetime
from bson import ObjectId


# =============================================================================
# PyObjectId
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
# STEERING CAPABILITY
# =============================================================================

class SteeringCapability(BaseModel):
    velocity_ms:        Optional[float] = Field(None, ge=0, serialization_alias="velocityMs")
    steering_angle_deg: Optional[float] = Field(None, ge=0, le=90, serialization_alias="steeringAngleDeg")

    model_config = ConfigDict(populate_by_name=True)


# =============================================================================
# ASSUMPTIONS
# =============================================================================

class Assumption(BaseModel):
    assumption_id: str
    description:   str
    created_at:    datetime = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(populate_by_name=True)


class AssumptionCreate(BaseModel):
    description: str = Field(..., min_length=1)


class AssumptionUpdate(BaseModel):
    description: str = Field(..., min_length=1)


class AssumptionResponse(BaseModel):
    assumption_id: str      = Field(..., serialization_alias="assumptionId")
    description:   str
    created_at:    datetime = Field(..., serialization_alias="createdAt")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# =============================================================================
# VEHICLE INFO MODELS
#
# Automation type pattern accepts BOTH new and legacy values so existing
# MongoDB documents are never invalidated. No migration script required.
#
# New values (use these going forward):
#   driver_in_vehicle_autonomous
#   driver_in_vehicle_non_autonomous
#   driver_not_in_vehicle_autonomous
#
# Legacy values (still accepted, not written by new frontend):
#   driver_in_car_autonomous
#   driver_in_car_non_autonomous
#   driver_not_in_car_autonomous
# =============================================================================

class VehicleInfoUpdate(BaseModel):
    vehicle_type: Optional[str] = Field(
        None,
        pattern="^(motorcycle|passenger_car|mid_size_truck|heavy_duty_truck_bus)$"
    )
    automation_type: Optional[str] = Field(
        None,
        pattern=(
            "^("
            # ── New values ────────────────────────────────────────────────
            "driver_in_vehicle_autonomous"
            "|driver_in_vehicle_non_autonomous"
            "|driver_not_in_vehicle_autonomous"
            # ── Legacy values (kept valid, not written by new frontend) ───
            "|driver_in_car_autonomous"
            "|driver_in_car_non_autonomous"
            "|driver_not_in_car_autonomous"
            ")$"
        )
    )
    max_acceleration:    Optional[float]              = Field(None, ge=0)
    max_deceleration:    Optional[float]              = Field(None, ge=0)
    max_speed:           Optional[float]              = Field(None, ge=0)
    steering_capability: Optional[SteeringCapability] = None

    model_config = ConfigDict(populate_by_name=True)


class VehicleInfoInDB(BaseModel):
    id:                  Optional[PyObjectId]         = Field(default=None, alias="_id")
    hara_study_id:       str
    vehicle_type:        Optional[str]                = None
    automation_type:     Optional[str]                = None
    max_acceleration:    Optional[float]              = None
    max_deceleration:    Optional[float]              = None
    max_speed:           Optional[float]              = None
    steering_capability: Optional[SteeringCapability] = None
    updated_by:          Optional[str]                = None
    created_at:          datetime                     = Field(default_factory=datetime.utcnow)
    updated_at:          datetime                     = Field(default_factory=datetime.utcnow)
    assumptions:         List[Assumption]             = Field(default_factory=list)

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str, PyObjectId: str, datetime: lambda v: v.isoformat()},
    )


class VehicleInfoResponse(BaseModel):
    id:                  str
    hara_study_id:       str                          = Field(..., serialization_alias="haraStudyId")
    vehicle_type:        Optional[str]                = Field(None, serialization_alias="vehicleType")
    automation_type:     Optional[str]                = Field(None, serialization_alias="automationType")
    max_acceleration:    Optional[float]              = Field(None, serialization_alias="maxAcceleration")
    max_deceleration:    Optional[float]              = Field(None, serialization_alias="maxDeceleration")
    max_speed:           Optional[float]              = Field(None, serialization_alias="maxSpeed")
    steering_capability: Optional[SteeringCapability] = Field(None, serialization_alias="steeringCapability")
    assumptions:         List[AssumptionResponse]     = Field(default_factory=list)
    updated_by:          Optional[str]                = Field(None, serialization_alias="updatedBy")
    created_at:          datetime                     = Field(..., serialization_alias="createdAt")
    updated_at:          datetime                     = Field(..., serialization_alias="updatedAt")

    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )


# =============================================================================
# RAG RETRIEVAL SCHEMAS
# =============================================================================

class RetrievedChunk(BaseModel):
    chunk_id:     str
    score:        float
    text:         str
    part:         int
    clause:       str
    content_type: str

    model_config = ConfigDict(populate_by_name=True)


class RetrieveRequest(BaseModel):
    query:           str
    parts:           Optional[List[int]]  = None
    top_k:           Optional[int]        = None
    score_threshold: Optional[float]      = None
    caller:          Optional[str]        = None

    model_config = ConfigDict(populate_by_name=True)


class RetrieveResponse(BaseModel):
    context_block:   str
    chunks:          List[RetrievedChunk]
    rag_used:        bool
    chunks_returned: int
    timed_out:       bool

    model_config = ConfigDict(populate_by_name=True)