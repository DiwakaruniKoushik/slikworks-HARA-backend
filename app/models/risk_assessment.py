from pydantic import BaseModel, Field, ConfigDict, GetCoreSchemaHandler
from typing import Optional, Any, Literal
from datetime import datetime
from bson import ObjectId
from pydantic_core import core_schema


# ── Shared ObjectId helper (mirrors architecture models) ─────────────────────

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


# ── Literal types ─────────────────────────────────────────────────────────────

ExposureLevel       = Literal["E0","E1", "E2", "E3", "E4"]
SeverityLevel       = Literal["S0", "S1", "S2", "S3"]
ControllabilityLevel = Literal["C0", "C1", "C2", "C3"]
ASILLevel           = Literal["QM", "ASIL A", "ASIL B", "ASIL C", "ASIL D"]


# ── ASIL computation (never stored from AI — always derived) ──────────────────

_E_MAP = {"E0":0,"E1": 1, "E2": 2, "E3": 3, "E4": 4}
_S_MAP = {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
_C_MAP = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}


def compute_asil(
    exposure: ExposureLevel,
    severity: SeverityLevel,
    controllability: ControllabilityLevel,
) -> ASILLevel:
    total = _E_MAP[exposure] + _S_MAP[severity] + _C_MAP[controllability]
    if total >= 10:
        return "ASIL D"
    if total == 9:
        return "ASIL C"
    if total == 8:
        return "ASIL B"
    if total == 7:
        return "ASIL A"
    return "QM"


# ── Models ────────────────────────────────────────────────────────────────────

class RiskAssessmentBase(BaseModel):
    hara_study_id:              str
    hazard_id:                  str                          # e.g. "H001"
    scenario_id:                str                          # ObjectId string
    hazardous_event:            Optional[str]                = None
    exposure:                   Optional[ExposureLevel]      = None
    exposure_rationale:         Optional[str]                = None
    severity:                   Optional[SeverityLevel]      = None
    severity_rationale:         Optional[str]                = None
    controllability:            Optional[ControllabilityLevel] = None
    controllability_rationale:  Optional[str]                = None
    asil:                       Optional[ASILLevel]          = None
    safety_goal:                Optional[str]                = None
    safety_goal_id:             Optional[str]                = None   # SG-001 global sequential
    safe_state:                 Optional[str]                = None
    is_generated:               bool                         = False


class RiskAssessmentCreate(RiskAssessmentBase):
    pass


class RiskAssessmentUpdate(BaseModel):
    """All fields optional — used for both AI writes and manual overrides."""
    hazardous_event:            Optional[str]                = None
    exposure:                   Optional[ExposureLevel]      = None
    exposure_rationale:         Optional[str]                = None
    severity:                   Optional[SeverityLevel]      = None
    severity_rationale:         Optional[str]                = None
    controllability:            Optional[ControllabilityLevel] = None
    controllability_rationale:  Optional[str]                = None
    safety_goal:                Optional[str]                = None
    safe_state:                 Optional[str]                = None
    # NOTE: asil is intentionally excluded — always recomputed on save


class RiskAssessmentInDB(RiskAssessmentBase):
    id:         Optional[PyObjectId] = Field(default=None, alias="_id")
    created_at: datetime             = Field(default_factory=datetime.utcnow)
    updated_at: datetime             = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={
            ObjectId:   str,
            PyObjectId: str,
            datetime:   lambda v: v.isoformat(),
        },
    )


class RiskAssessmentResponse(BaseModel):
    id:                         str
    hara_study_id:              str
    hazard_id:                  str
    scenario_id:                str
    hazardous_event:            Optional[str]                = None
    exposure:                   Optional[ExposureLevel]      = None
    exposure_rationale:         Optional[str]                = None
    severity:                   Optional[SeverityLevel]      = None
    severity_rationale:         Optional[str]                = None
    controllability:            Optional[ControllabilityLevel] = None
    controllability_rationale:  Optional[str]                = None
    asil:                       Optional[ASILLevel]          = None
    safety_goal:                Optional[str]                = None
    safety_goal_id:             Optional[str]                = None
    safe_state:                 Optional[str]                = None
    is_generated:               bool
    created_at:                 datetime
    updated_at:                 datetime

    model_config = ConfigDict(
        from_attributes=True,
        alias_generator=lambda f: ''.join(
            w.capitalize() if i > 0 else w
            for i, w in enumerate(f.split('_'))
        ),
        populate_by_name=True,
        by_alias=True,
    )


# ── Request / response shapes for the generate-all endpoint ──────────────────

class GenerateAllRequest(BaseModel):
    project_id:  str
    requested_by: str


class GenerateAllResponse(BaseModel):
    generated:        int
    skipped:          int
    failed:           int
    missing_exposure: int   # pairs skipped because user has not set exposure yet
    results:          list[RiskAssessmentResponse]