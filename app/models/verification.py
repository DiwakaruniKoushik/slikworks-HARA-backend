from pydantic import BaseModel, Field, ConfigDict
from typing import List

from app.models.risk_assessment import RiskAssessmentResponse


class Stage1VerifyRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")

    model_config = ConfigDict(populate_by_name=True)


class Stage1Details(BaseModel):
    duplicate_hazards_removed:     int = Field(0, serialization_alias="duplicateHazardsRemoved")
    duplicate_scenarios_removed:   int = Field(0, serialization_alias="duplicateScenariosRemoved")
    duplicate_assessments_removed: int = Field(0, serialization_alias="duplicateAssessmentsRemoved")
    orphan_assessments_removed:    int = Field(0, serialization_alias="orphanAssessmentsRemoved")
    blank_hazardous_events_filled: int = Field(0, serialization_alias="blankHazardousEventsFilled")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class Stage1VerifyResponse(BaseModel):
    stage:        int                          = 1
    name:         str                          = "Data Integrity"
    issues_found: int                          = Field(0, serialization_alias="issuesFound")
    issues_fixed: int                          = Field(0, serialization_alias="issuesFixed")
    details:      Stage1Details
    assessments:  List[RiskAssessmentResponse] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# =============================================================================
# Stage 2 — Text Quality (abbreviations, units, grammar)
# =============================================================================

class Stage2VerifyRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")

    model_config = ConfigDict(populate_by_name=True)


class Stage2Details(BaseModel):
    abbreviations_expanded: int = Field(0, serialization_alias="abbreviationsExpanded")
    units_converted:        int = Field(0, serialization_alias="unitsConverted")
    grammar_fixes:          int = Field(0, serialization_alias="grammarFixes")
    fields_modified:        int = Field(0, serialization_alias="fieldsModified")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class Stage2VerifyResponse(BaseModel):
    stage:        int                          = 2
    name:         str                          = "Text Quality"
    issues_found: int                          = Field(0, serialization_alias="issuesFound")
    issues_fixed: int                          = Field(0, serialization_alias="issuesFixed")
    details:      Stage2Details
    assessments:  List[RiskAssessmentResponse] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# =============================================================================
# Stage 3 — Assumption Compliance
# =============================================================================

class Stage3VerifyRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")

    model_config = ConfigDict(populate_by_name=True)


class Stage3Details(BaseModel):
    assumptions_loaded:      int       = Field(0, serialization_alias="assumptionsLoaded")
    violations_detected:     int       = Field(0, serialization_alias="violationsDetected")
    fields_corrected:        int       = Field(0, serialization_alias="fieldsCorrected")
    asils_recomputed:        int       = Field(0, serialization_alias="asilsRecomputed")
    rows_marked_na:          int       = Field(0, serialization_alias="rowsMarkedNa")
    na_blocked:              int       = Field(0, serialization_alias="naBlocked")
    na_blocked_reasons:      List[str] = Field(default_factory=list, serialization_alias="naBlockedReasons")
    flagged_assumption_ids:  List[str] = Field(default_factory=list, serialization_alias="flaggedAssumptionIds")
    skipped_no_assumptions:  bool      = Field(False, serialization_alias="skippedNoAssumptions")
    #------- SOTIF additions ---------
    missing_crash_types:     int       = Field(False, serialization_alias="missingCrashTypes")
    unreasonable_risks_recomputed: int = Field(0, serialization_alias="unreasonableRisksRecomputed")
    #------- ISO 12100 additions ---------
    plrs_recomputed:         int       = Field(0, serialization_alias="plrsRecomputed")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class Stage3VerifyResponse(BaseModel):
    stage:        int                          = 3
    name:         str                          = "Assumption Compliance"
    issues_found: int                          = Field(0, serialization_alias="issuesFound")
    issues_fixed: int                          = Field(0, serialization_alias="issuesFixed")
    details:      Stage3Details
    assessments:  List[RiskAssessmentResponse] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# =============================================================================
# Stage 4 — Score Consistency
# =============================================================================

class Stage4VerifyRequest(BaseModel):
    project_id:   str = Field(..., alias="projectId")
    requested_by: str = Field(..., alias="requestedBy")

    model_config = ConfigDict(populate_by_name=True)


class Stage4Details(BaseModel):
    severity_corrections:        int = Field(0, serialization_alias="severityCorrections")
    controllability_corrections: int = Field(0, serialization_alias="controllabilityCorrections")
    asils_recomputed:            int = Field(0, serialization_alias="asilsRecomputed")
    severity_clusters:           int = Field(0, serialization_alias="severityClusters")
    controllability_clusters:    int = Field(0, serialization_alias="controllabilityClusters")
    rows_with_changes:           int = Field(0, serialization_alias="rowsWithChanges")
    #------- SOTIF additions ---------
    crash_type_mismatches_corrected: int = Field(0, serialization_alias="crashTypeMismatchesCorrected")
    crash_type_mismatches_flagged:   int = Field(0, serialization_alias="crashTypeMismatchesFlagged")
    unreasonable_risks_recomputed:   int = Field(0, serialization_alias="unreasonableRisksRecomputed")
    #------- ISO 12100 additions ---------
    frequency_corrections:       int = Field(0, serialization_alias="frequencyCorrections")
    possibility_corrections:     int = Field(0, serialization_alias="possibilityCorrections")
    frequency_clusters:          int = Field(0, serialization_alias="frequencyClusters")
    possibility_clusters:        int = Field(0, serialization_alias="possibilityClusters")
    plrs_recomputed:             int = Field(0, serialization_alias="plrsRecomputed")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class Stage4VerifyResponse(BaseModel):
    stage:        int                          = 4
    name:         str                          = "Score Consistency"
    issues_found: int                          = Field(0, serialization_alias="issuesFound")
    issues_fixed: int                          = Field(0, serialization_alias="issuesFixed")
    details:      Stage4Details
    assessments:  List[RiskAssessmentResponse] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)