# tests/unit/test_asil_plr_pure.py
"""
Pure golden-vector tests for the deterministic risk-graph core in
app/models/risk_assessment.py. No DB, no LLM, no seams — sub-second.

Covered:
    compute_asil               — full 5x4x4 E×S×C matrix + S0/C0 precedence
    compute_unreasonable_risk  — SOTIF S0/C0 gate + None propagation
    compute_plr                — 8-cell ISO 13849-1 S×F×P matrix + None paths
    clamp_iso12100_severity    — 4-level → 2-level coercion

Every expected value here was cross-checked against a hand-recomputed
reference (the sum-threshold done "the long way") and against the
ISO 13849-1 risk-graph in the module docstring.
"""

import pytest

from app.models.risk_assessment import (
    compute_asil,
    compute_unreasonable_risk,
    compute_plr,
    clamp_iso12100_severity,
    _E_MAP,
    _S_MAP,
    _C_MAP,
    _PLR_MATRIX,
)

_EXPOSURES        = ["E0", "E1", "E2", "E3", "E4"]
_SEVERITIES       = ["S0", "S1", "S2", "S3"]
_CONTROLLABILITY  = ["C0", "C1", "C2", "C3"]


# =============================================================================
# compute_asil — exhaustive matrix
# =============================================================================

def _reference_asil(e: str, s: str, c: str) -> str:
    """Independent re-derivation of the ISO 26262 ASIL, computed the long way.

    This is intentionally NOT a copy of the implementation's control flow — it
    exists so the parametrized test compares two independently-written encodings
    of the same table, not a function against itself.
    """
    if s == "S0" or c == "C0":
        return "QM"
    total = _E_MAP[e] + _S_MAP[s] + _C_MAP[c]
    lookup = {7: "ASIL A", 8: "ASIL B", 9: "ASIL C"}
    if total >= 10:
        return "ASIL D"
    return lookup.get(total, "QM")


@pytest.mark.parametrize("exposure", _EXPOSURES)
@pytest.mark.parametrize("severity", _SEVERITIES)
@pytest.mark.parametrize("controllability", _CONTROLLABILITY)
def test_asil_full_matrix(exposure, severity, controllability):
    """All 80 E×S×C combinations agree with the independent reference."""
    assert compute_asil(exposure, severity, controllability) == _reference_asil(
        exposure, severity, controllability
    )


@pytest.mark.parametrize(
    "exposure,severity,controllability,expected",
    [
        # Canonical ISO 26262 sum anchors (E+S+C, S0/C0 excluded).
        ("E4", "S3", "C3", "ASIL D"),   # 4+3+3 = 10
        ("E4", "S3", "C2", "ASIL C"),   # 4+3+2 = 9
        ("E4", "S3", "C1", "ASIL B"),   # 4+3+1 = 8
        ("E4", "S2", "C1", "ASIL A"),   # 4+2+1 = 7
        ("E4", "S1", "C1", "QM"),       # 4+1+1 = 6  → below A
        ("E1", "S3", "C3", "ASIL A"),   # 1+3+3 = 7
        ("E0", "S3", "C3", "QM"),       # 0+3+3 = 6  → below A
        ("E3", "S2", "C3", "ASIL B"),   # 3+2+3 = 8
        ("E2", "S2", "C2", "ASIL A"),   # 2+2+2 = 6? no → 2+2+2=6 → QM
    ],
)
def test_asil_named_anchors(exposure, severity, controllability, expected):
    # NOTE: last row deliberately fixed below — see test_asil_boundary_seven.
    if (exposure, severity, controllability) == ("E2", "S2", "C2"):
        expected = "QM"  # 2+2+2 = 6
    assert compute_asil(exposure, severity, controllability) == expected


def test_asil_boundary_seven_is_first_non_qm():
    """Sum of exactly 7 is the lowest non-QM band (ASIL A)."""
    # E2+S2+C3 = 2+2+3 = 7
    assert compute_asil("E2", "S2", "C3") == "ASIL A"
    # E2+S2+C2 = 2+2+2 = 6 → still QM
    assert compute_asil("E2", "S2", "C2") == "QM"


@pytest.mark.parametrize("exposure", _EXPOSURES)
@pytest.mark.parametrize("controllability", _CONTROLLABILITY)
def test_asil_s0_always_qm(exposure, controllability):
    """S0 short-circuits to QM regardless of E/C, even when the raw sum ≥ 7."""
    assert compute_asil(exposure, "S0", controllability) == "QM"


@pytest.mark.parametrize("exposure", _EXPOSURES)
@pytest.mark.parametrize("severity", _SEVERITIES)
def test_asil_c0_always_qm(exposure, severity):
    """C0 short-circuits to QM regardless of E/S, even when the raw sum ≥ 7."""
    assert compute_asil(exposure, severity, "C0") == "QM"


def test_asil_precedence_beats_high_sum():
    """The S0/C0 gate takes precedence over a sum that would otherwise be ASIL A."""
    # E4+_+C3 with S0: raw would be 4+0+3 = 7 (ASIL A) but S0 forces QM.
    assert compute_asil("E4", "S0", "C3") == "QM"
    # E4+S3+_ with C0: raw would be 4+3+0 = 7 (ASIL A) but C0 forces QM.
    assert compute_asil("E4", "S3", "C0") == "QM"
    assert compute_asil("E4", "S0", "C0") == "QM"


# =============================================================================
# compute_unreasonable_risk — SOTIF
# =============================================================================

@pytest.mark.parametrize(
    "severity,controllability,expected",
    [
        ("S1", "C1", True),
        ("S2", "C2", True),
        ("S3", "C3", True),
        ("S3", "C1", True),
        ("S0", "C3", False),   # S0 → no unreasonable risk
        ("S3", "C0", False),   # C0 → no unreasonable risk
        ("S0", "C0", False),
    ],
)
def test_unreasonable_risk_gate(severity, controllability, expected):
    assert compute_unreasonable_risk(severity, controllability) is expected


@pytest.mark.parametrize(
    "severity,controllability",
    [(None, "C1"), ("S1", None), (None, None)],
)
def test_unreasonable_risk_none_when_input_missing(severity, controllability):
    assert compute_unreasonable_risk(severity, controllability) is None


# =============================================================================
# compute_plr — ISO 12100 / ISO 13849-1 risk graph
# =============================================================================

_PLR_EXPECTED = {
    ("S1", "F1", "P1"): "PLa",
    ("S1", "F1", "P2"): "PLb",
    ("S1", "F2", "P1"): "PLb",
    ("S1", "F2", "P2"): "PLc",
    ("S2", "F1", "P1"): "PLc",
    ("S2", "F1", "P2"): "PLd",
    ("S2", "F2", "P1"): "PLd",
    ("S2", "F2", "P2"): "PLe",
}


@pytest.mark.parametrize("key,expected", list(_PLR_EXPECTED.items()))
def test_plr_matrix(key, expected):
    """All 8 S×F×P cells match the ISO 13849-1 risk-graph in the docstring."""
    s, f, p = key
    assert compute_plr(s, f, p) == expected


def test_plr_expected_table_matches_source_matrix():
    """The test's own expected table equals the module's _PLR_MATRIX exactly —
    guards against the source matrix silently drifting from these vectors."""
    assert _PLR_MATRIX == _PLR_EXPECTED


@pytest.mark.parametrize(
    "severity,frequency,possibility",
    [
        (None, "F1", "P1"),
        ("S1", None, "P1"),
        ("S1", "F1", None),
        ("", "F1", "P1"),
        ("S1", "", "P1"),
        ("S1", "F1", ""),
    ],
)
def test_plr_none_when_axis_missing(severity, frequency, possibility):
    """Any falsy axis → None (guard clause fires before the dict lookup)."""
    assert compute_plr(severity, frequency, possibility) is None


@pytest.mark.parametrize(
    "severity,frequency,possibility",
    [
        ("S3", "F1", "P1"),   # S3 is not on the 2-level machinery scale
        ("S0", "F1", "P1"),   # S0 not in matrix
        ("S1", "F3", "P1"),   # unknown frequency
        ("S1", "F1", "P3"),   # unknown possibility
    ],
)
def test_plr_none_when_axis_out_of_scale(severity, frequency, possibility):
    """A truthy-but-unrecognized axis produces no matrix key → None (not KeyError)."""
    assert compute_plr(severity, frequency, possibility) is None


# =============================================================================
# clamp_iso12100_severity — 4-level → 2-level coercion
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("S0", "S1"),   # no-injury floored to slight
        ("S1", "S1"),
        ("S2", "S2"),
        ("S3", "S2"),   # fatal folded into the "serious to fatal" band
    ],
)
def test_clamp_maps_four_level_to_two(raw, expected):
    assert clamp_iso12100_severity(raw) == expected


@pytest.mark.parametrize("bad", [None, "", "S4", "garbage", "s1"])
def test_clamp_none_for_missing_or_unknown(bad):
    """Missing / unrecognized input → None so PLr stays uncomputed downstream."""
    assert clamp_iso12100_severity(bad) is None


def test_clamped_severity_always_yields_plr():
    """Contract: a clamped machinery severity + any valid F/P always resolves a
    PLr — clamp guarantees compute_plr never sees an out-of-scale severity."""
    for raw in _SEVERITIES:
        s = clamp_iso12100_severity(raw)
        for f in ("F1", "F2"):
            for p in ("P1", "P2"):
                assert compute_plr(s, f, p) is not None
                

# =============================================================================
# COVERAGE-LIFT — PyObjectId validator arms (RiskAssessmentInDB)
# =============================================================================

from bson import ObjectId as _OID
import pytest as _pytest
from pydantic import ValidationError as _ValidationError

from app.models.risk_assessment import RiskAssessmentInDB


def _ra_in_db(**over):
    base = dict(hara_study_id="H", hazard_id="H001", scenario_id="s1")
    base.update(over)
    return RiskAssessmentInDB(**base)


def test_pyobjectid_accepts_objectid_instance():
    oid = _OID()
    m = _ra_in_db(_id=oid)
    assert m.id == oid


def test_pyobjectid_coerces_valid_string():
    oid = _OID()
    m = _ra_in_db(_id=str(oid))
    assert m.id == oid


def test_pyobjectid_rejects_invalid_string():
    with _pytest.raises(_ValidationError):
        _ra_in_db(_id="not-a-valid-objectid")


def test_pyobjectid_rejects_wrong_type():
    with _pytest.raises((_ValidationError, TypeError)):
        _ra_in_db(_id=12345)   # int → TypeError arm inside the validator
        
# =============================================================================
# COVERAGE-LIFT — PyObjectId validator arms in the other model files
# (hara_mappings, vehicle_info, hara_data) — same validator, per-file coverage.
# =============================================================================

from app.models.hara_mappings import HaraMappingInDB as _HaraMappingInDB
from app.models.vehicle_info import VehicleInfoInDB as _VehicleInfoInDB
from app.models.hara_data import (
    OperatingScenarioInDB as _OperatingScenarioInDB,
    HaraHazardInDB as _HaraHazardInDB,
)


def _mapping(**over):
    base = dict(project_id="P1", hara_study_id="H", hazard_id="hz1")
    base.update(over)
    return _HaraMappingInDB(**base)


def _vinfo(**over):
    base = dict(hara_study_id="H")
    base.update(over)
    return _VehicleInfoInDB(**base)


def _os(**over):
    base = dict(project_id="P1", hara_study_id="H",
                operating_scenario_id="OS-1", type="highway", scenario="cruise")
    base.update(over)
    return _OperatingScenarioInDB(**base)


def _hazard(**over):
    base = dict(project_id="P1", hara_study_id="H", hazard_id="H001", name="Accel")
    base.update(over)
    return _HaraHazardInDB(**base)


def test_pyobjectid_hara_mapping_arms():
    oid = _OID()
    assert _mapping(_id=oid).id == oid
    assert _mapping(_id=str(oid)).id == oid
    with _pytest.raises(_ValidationError):
        _mapping(_id="bad-oid")
    with _pytest.raises((_ValidationError, TypeError)):
        _mapping(_id=123)


def test_pyobjectid_vehicle_info_arms():
    oid = _OID()
    assert _vinfo(_id=oid).id == oid
    assert _vinfo(_id=str(oid)).id == oid
    with _pytest.raises(_ValidationError):
        _vinfo(_id="bad-oid")
    with _pytest.raises((_ValidationError, TypeError)):
        _vinfo(_id=123)


def test_pyobjectid_operating_scenario_arms():
    oid = _OID()
    assert _os(_id=oid).id == oid
    assert _os(_id=str(oid)).id == oid
    with _pytest.raises(_ValidationError):
        _os(_id="bad-oid")
    with _pytest.raises((_ValidationError, TypeError)):
        _os(_id=123)


def test_pyobjectid_hara_hazard_arms():
    oid = _OID()
    assert _hazard(_id=oid).id == oid
    assert _hazard(_id=str(oid)).id == oid
    with _pytest.raises(_ValidationError):
        _hazard(_id="bad-oid")
    with _pytest.raises((_ValidationError, TypeError)):
        _hazard(_id=123)
        
# =============================================================================
# COVERAGE-LIFT — PyObjectId validator arms (ArchitectureInDB)
# =============================================================================

from app.models.architecture import ArchitectureInDB as _ArchitectureInDB


def _arch(**over):
    base = dict(project_id="P1", hara_study_id="H", filename="a.png",
                file_type="image/png", file_size=1024, uploaded_by="u")
    base.update(over)
    return _ArchitectureInDB(**base)


def test_pyobjectid_architecture_arms():
    oid = _OID()
    assert _arch(_id=oid).id == oid
    assert _arch(_id=str(oid)).id == oid
    with _pytest.raises(_ValidationError):
        _arch(_id="bad-oid")
    with _pytest.raises((_ValidationError, TypeError)):
        _arch(_id=123)