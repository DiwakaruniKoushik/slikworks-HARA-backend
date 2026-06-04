from pydantic import BaseModel, Field, ConfigDict, GetCoreSchemaHandler, model_validator
from typing import Optional, Any, Literal, List
from datetime import datetime
from bson import ObjectId
from pydantic_core import core_schema


# ── Shared ObjectId helper ────────────────────────────────────────────────────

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

ExposureLevel        = Literal["E0", "E1", "E2", "E3", "E4"]
SeverityLevel        = Literal["S0", "S1", "S2", "S3"]
ControllabilityLevel = Literal["C0", "C1", "C2", "C3"]
ASILLevel            = Literal["QM", "ASIL A", "ASIL B", "ASIL C", "ASIL D"]
AssessmentStatus     = Literal["in_progress", "in_review", "completed"]

# ISO 12100 (machinery safety) — ISO 13849-1 risk-graph axes.
# Severity reuses SeverityLevel ("S1"/"S2"). PLr (the graded output) is stored
# as a free string because the authoritative S/F/P→PLr labels come from a
# user-supplied matrix (default labels: PLa..PLe).
FrequencyLevel       = Literal["F1", "F2"]   # frequency/duration of exposure
PossibilityLevel     = Literal["P1", "P2"]   # possibility of avoiding harm


# ── ASIL computation (ISO 26262 only) ────────────────────────────────────────

_E_MAP = {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "E4": 4}
_S_MAP = {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
_C_MAP = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}


def compute_asil(
    exposure: ExposureLevel,
    severity: SeverityLevel,
    controllability: ControllabilityLevel,
) -> ASILLevel:
    # S0 = no injuries, C0 = fully controllable — always QM regardless of exposure
    if severity == "S0" or controllability == "C0":
        return "QM"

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


# ── Unreasonable risk computation (SOTIF / ISO 21448 only) ───────────────────

def compute_unreasonable_risk(
    severity: Optional[SeverityLevel],
    controllability: Optional[ControllabilityLevel],
) -> Optional[bool]:
    """
    ISO 21448 unreasonable risk determination.
    Unreasonable risk = severity > S0 AND controllability > C0.
    Returns None if either input is missing.
    """
    if severity is None or controllability is None:
        return None
    return severity != "S0" and controllability != "C0"


# ── PLr computation (ISO 12100 / ISO 13849-1 risk graph — machinery only) ─────
#
# Authoritative 8-cell S×F×P → PLr matrix, per the user-supplied ISO 13849-1
# risk graph:
#   S = severity (S1 slight / S2 serious-to-fatal),
#   F = frequency/duration of exposure (F1 seldom / F2 frequent-continuous),
#   P = possibility of avoiding harm (P1 possible / P2 scarcely possible).
#
#        S1·F1·P1→PLa   S1·F1·P2→PLb   S1·F2·P1→PLb   S1·F2·P2→PLc
#        S2·F1·P1→PLc   S2·F1·P2→PLd   S2·F2·P1→PLd   S2·F2·P2→PLe
#
# compute_plr and the Stage-3/4 verification recompute both read from this single
# dict, so one edit propagates everywhere.

_PLR_MATRIX: dict[tuple[str, str, str], str] = {
    ("S1", "F1", "P1"): "PLa", ("S1", "F1", "P2"): "PLb",
    ("S1", "F2", "P1"): "PLb", ("S1", "F2", "P2"): "PLc",
    ("S2", "F1", "P1"): "PLc", ("S2", "F1", "P2"): "PLd",
    ("S2", "F2", "P1"): "PLd", ("S2", "F2", "P2"): "PLe",
}


def compute_plr(
    severity: Optional[SeverityLevel],
    frequency: Optional[FrequencyLevel],
    possibility: Optional[PossibilityLevel],
) -> Optional[str]:
    """
    ISO 12100 Performance Level required (PLr), via the ISO 13849-1 risk graph.
    Deterministic S×F×P lookup over _PLR_MATRIX. Returns None if any axis is
    missing. The LLM never produces PLr — it is always computed server-side.
    """
    if not severity or not frequency or not possibility:
        return None
    return _PLR_MATRIX.get((severity, frequency, possibility))


# ISO 12100 / ISO 13849-1 uses a TWO-level severity scale (S1, S2) — unlike the
# four-level ISO 26262 scale (S0–S3) the shared `severity` field is typed for.
# The LLM is prompted for S1/S2 but can still emit S0/S3; clamp it onto the
# 2-level scale so a machinery study never stores an out-of-range severity:
#   S0 (no injury)  → S1 (floor)
#   S3 (fatal)      → S2 (ISO 13849-1 S2 = "serious to fatal" already covers death)
_ISO12100_SEVERITY_MAP: dict[str, str] = {"S0": "S1", "S1": "S1", "S2": "S2", "S3": "S2"}


def clamp_iso12100_severity(severity: Optional[str]) -> Optional[str]:
    """Coerce a severity value onto the ISO 13849-1 two-level scale (S1/S2).
    Returns None for missing or unrecognised input so PLr stays uncomputed."""
    if not severity:
        return None
    return _ISO12100_SEVERITY_MAP.get(severity)


# ── Comment models ────────────────────────────────────────────────────────────

class RiskAssessmentCommentBase(BaseModel):
    user_id:   str
    user_name: str
    text:      str
    parent_id: Optional[str] = None

class RiskAssessmentCommentInDB(RiskAssessmentCommentBase):
    id:        str      = Field(default_factory=lambda: str(ObjectId()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    edited_at: Optional[datetime] = None

class RiskAssessmentCommentResponse(BaseModel):
    id:        str
    user_id:   str                = Field(..., serialization_alias="userId")
    user_name: str                = Field(..., serialization_alias="userName")
    text:      str
    timestamp: datetime
    parent_id: Optional[str]      = Field(None, serialization_alias="parentId")
    edited_at: Optional[datetime] = Field(None, serialization_alias="editedAt")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

class AddRiskAssessmentCommentRequest(BaseModel):
    user_id:   str
    user_name: str
    text:      str
    parent_id: Optional[str] = None


# ── Core assessment models ────────────────────────────────────────────────────

class RiskAssessmentBase(BaseModel):
    hara_study_id:              str
    hazard_id:                  str
    scenario_id:                str
    hazardous_event:            Optional[str]                  = None
    # hazardous_event_rationale:  Optional[str]                  = None
    exposure:                   Optional[ExposureLevel]        = None
    exposure_rationale:         Optional[str]                  = None
    severity:                   Optional[SeverityLevel]        = None
    severity_rationale:         Optional[str]                  = None
    controllability:            Optional[ControllabilityLevel] = None
    controllability_rationale:  Optional[str]                  = None
    # ISO 26262 fields
    asil:                       Optional[ASILLevel]            = None
    # SOTIF (ISO 21448) fields — always None for ISO 26262 studies
    unreasonable_risk:          Optional[bool]                 = None
    # ISO 12100 (machinery) fields — always None for ISO 26262 / SOTIF studies.
    # severity is reused for S1/S2; plr is computed server-side from the matrix.
    frequency:                  Optional[FrequencyLevel]       = None
    frequency_rationale:        Optional[str]                  = None
    possibility_of_avoidance:   Optional[PossibilityLevel]     = None
    possibility_rationale:      Optional[str]                  = None
    plr:                        Optional[str]                  = None
    safety_goal:                Optional[str]                  = None
    safety_goal_id:             Optional[str]                  = None
    safe_state:                 Optional[str]                  = None
    is_generated:               bool                           = False
    not_applicable:             Optional[bool]                 = None
    not_applicable_reason:      Optional[str]                  = None
    status:                     Optional[AssessmentStatus]     = None
    # temporary — remove before production
    rag_chunks:                 Optional[List[dict]]           = None
    crash_type:                 Optional[str]                  = None
    crash_type_ai_suggested:    bool                           = False
    ac:                         Optional[dict]                 = None
    change_log:                 Optional[List[dict]]           = None
    change_log_reviewed_at:     Optional[datetime]             = None
 
class RiskAssessmentCreate(RiskAssessmentBase):
    pass


class RiskAssessmentUpdate(BaseModel):
    """All fields optional — used for both AI writes and manual overrides."""
    hazardous_event:            Optional[str]                  = None
    # hazardous_event_rationale:  Optional[str]                  = None
    exposure:                   Optional[ExposureLevel]        = None
    exposure_rationale:         Optional[str]                  = None
    severity:                   Optional[SeverityLevel]        = None
    severity_rationale:         Optional[str]                  = None
    controllability:            Optional[ControllabilityLevel] = None
    controllability_rationale:  Optional[str]                  = None
    # ISO 12100 (machinery) fields — client-writable; plr is excluded (server-only)
    frequency:                  Optional[FrequencyLevel]       = None
    frequency_rationale:        Optional[str]                  = None
    possibility_of_avoidance:   Optional[PossibilityLevel]     = None
    possibility_rationale:      Optional[str]                  = None
    safety_goal:                Optional[str]                  = None
    safety_goal_id:             Optional[str]                  = None
    safe_state:                 Optional[str]                  = None
    not_applicable:             Optional[bool]                 = None
    not_applicable_reason:      Optional[str]                  = None
    status:                     Optional[AssessmentStatus]     = None
    # NOTE: asil, unreasonable_risk and plr are intentionally excluded —
    # always recomputed server-side on save, never accepted from client.


class RiskAssessmentInDB(RiskAssessmentBase):
    id:                Optional[PyObjectId]             = Field(default=None, alias="_id")
    comments:          List[RiskAssessmentCommentInDB]  = Field(default_factory=list)
    created_at:        datetime                         = Field(default_factory=datetime.utcnow)
    updated_at:        datetime                         = Field(default_factory=datetime.utcnow)
    # Explicitly re-declared so Pydantic doesn't raise "Field required"
    # for older documents that predate these columns.
    rag_chunks:          Optional[List[dict]] = None
    unreasonable_risk:   Optional[bool]       = None
    crash_type: Optional[str] = None
    crash_type_ai_suggested: bool = False
    ac: Optional[dict] = None
    change_log: Optional[List[dict]] = None
    change_log_reviewed_at:     Optional[datetime]             = None
    # ISO 12100 (machinery) — re-declared for legacy docs predating these columns
    frequency: Optional[FrequencyLevel] = None
    frequency_rationale: Optional[str] = None
    possibility_of_avoidance: Optional[PossibilityLevel] = None
    possibility_rationale: Optional[str] = None
    plr: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def coerce_comments(cls, values):
        if isinstance(values, dict) and "comments" in values:
            raw = values["comments"]
            coerced = []
            for c in (raw or []):
                if isinstance(c, dict):
                    coerced.append(RiskAssessmentCommentInDB(**c))
                else:
                    coerced.append(c)
            values["comments"] = coerced
        return values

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
    hazardous_event:            Optional[str]                  = None
    # hazardous_event_rationale:  Optional[str]                  = None
    exposure:                   Optional[ExposureLevel]        = None
    exposure_rationale:         Optional[str]                  = None
    severity:                   Optional[SeverityLevel]        = None
    severity_rationale:         Optional[str]                  = None
    controllability:            Optional[ControllabilityLevel] = None
    controllability_rationale:  Optional[str]                  = None
    asil:                       Optional[ASILLevel]            = None
    unreasonable_risk:          Optional[bool]                 = None   # SOTIF only
    # ISO 12100 (machinery) — None for ISO 26262 / SOTIF
    frequency:                  Optional[FrequencyLevel]       = None
    frequency_rationale:        Optional[str]                  = None
    possibility_of_avoidance:   Optional[PossibilityLevel]     = None
    possibility_rationale:      Optional[str]                  = None
    plr:                        Optional[str]                  = None
    safety_goal:                Optional[str]                  = None
    safety_goal_id:             Optional[str]                  = None
    safe_state:                 Optional[str]                  = None
    is_generated:               bool
    comments:                   List[RiskAssessmentCommentResponse] = Field(default_factory=list)
    created_at:                 datetime
    updated_at:                 datetime
    not_applicable:             Optional[bool]                 = None
    not_applicable_reason:      Optional[str]                  = None
    status:                     Optional[AssessmentStatus]     = None
    # temporary — remove before production
    rag_chunks:                 Optional[List[dict]]           = None
    crash_type:              Optional[str]  = None
    change_log:                 Optional[List[dict]]           = None
    crash_type_ai_suggested: bool           = False
    ac:                      Optional[dict] = None
    change_log_reviewed_at:     Optional[datetime]             = None
 
    
    model_config = ConfigDict(
        from_attributes=True,
        alias_generator=lambda f: ''.join(
            w.capitalize() if i > 0 else w
            for i, w in enumerate(f.split('_'))
        ),
        populate_by_name=True,
        by_alias=True,
    )


# ── Safety goal list ──────────────────────────────────────────────────────────

class SafetyGoalSummary(BaseModel):
    safety_goal_id: str           = Field(..., serialization_alias="safetyGoalId")
    safety_goal:    str           = Field(..., serialization_alias="safetyGoal")
    safe_state:     Optional[str] = Field(None, serialization_alias="safeState")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Safe state propagation ────────────────────────────────────────────────────

class PropagateSafeStateRequest(BaseModel):
    safe_state: Optional[str] = Field(None, alias="safeState")
    updated_by: str           = Field(..., alias="updatedBy")
    project_id: str           = Field(..., alias="projectId")

    model_config = ConfigDict(populate_by_name=True)

class PropagateSafeStateResponse(BaseModel):
    updated_count: int = Field(..., serialization_alias="updatedCount")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Safety goal text propagation ──────────────────────────────────────────────

class PropagateGoalTextRequest(BaseModel):
    new_text:   str = Field(..., alias="newText")
    updated_by: str = Field(..., alias="updatedBy")
    project_id: str = Field(..., alias="projectId")

    model_config = ConfigDict(populate_by_name=True)

class PropagateGoalTextResponse(BaseModel):
    updated_count: int = Field(..., serialization_alias="updatedCount")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Generate all ──────────────────────────────────────────────────────────────

class GenerateAllRequest(BaseModel):
    project_id:   str
    requested_by: str
    force:        bool = False

class GenerateAllResponse(BaseModel):
    generated:        int
    skipped:          int
    failed:           int
    missing_exposure: int
    results:          list[RiskAssessmentResponse]