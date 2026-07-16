# tests/unit/test_controllability_pure.py
"""
Pure tests for the controllability + ASIL-recompute helpers on
RiskAssessmentService (app/services/risk_assessment_service.py).

These three methods are pure — they never touch the DB or the LLM — but they
live on a class whose __init__ constructs repos and Mongo collections. So we
reach them without paying for __init__:

    * _compute_weighted_controllability — @staticmethod → call off the class
    * _recompute_asil                   — @staticmethod → call off the class
    * _resolve_controllability          — instance method that ignores `self`
                                          → build via object.__new__ (no __init__)

Covered:
    weighted ceil-mean (new + legacy autonomous types)
    all resolve_controllability branches incl. fallbacks and both legacy aliases
    recompute_asil change/existing precedence and the "missing axis → no key" path
"""

import pytest

from app.services.risk_assessment_service import RiskAssessmentService, _C_MAP


# A service instance whose __init__ (which builds repos + collections) is skipped.
# Safe only because the methods under test never dereference self.
@pytest.fixture(scope="module")
def svc() -> RiskAssessmentService:
    return object.__new__(RiskAssessmentService)


_CTRL = ["C0", "C1", "C2", "C3"]
_WEIGHTED_TYPES = ["driver_in_vehicle_autonomous", "driver_in_car_autonomous"]
_NOT_IN_VEHICLE = ["driver_not_in_vehicle_autonomous", "driver_not_in_car_autonomous"]
_DRIVER_TYPES   = ["driver_in_vehicle_non_autonomous", "driver_in_car_non_autonomous", "", "unknown_type"]


# =============================================================================
# _compute_weighted_controllability — ceil( (dc+tc)/2 ), clamped 0..3
# =============================================================================

@pytest.mark.parametrize("driver_c", _CTRL)
@pytest.mark.parametrize("traffic_c", _CTRL)
def test_weighted_matrix(driver_c, traffic_c):
    """All 16 combos equal an independently-computed ceil-mean of the ranks."""
    import math
    expected_idx = max(0, min(3, math.ceil((_C_MAP[driver_c] + _C_MAP[traffic_c]) / 2)))
    expected = _CTRL[expected_idx]
    assert RiskAssessmentService._compute_weighted_controllability(driver_c, traffic_c) == expected


@pytest.mark.parametrize(
    "driver_c,traffic_c,expected",
    [
        ("C0", "C0", "C0"),   # ceil(0/2)=0
        ("C0", "C1", "C1"),   # ceil(1/2)=1
        ("C1", "C1", "C1"),   # ceil(2/2)=1
        ("C1", "C2", "C2"),   # ceil(3/2)=2
        ("C2", "C3", "C3"),   # ceil(5/2)=3
        ("C3", "C3", "C3"),   # ceil(6/2)=3
    ],
)
def test_weighted_anchors(driver_c, traffic_c, expected):
    assert RiskAssessmentService._compute_weighted_controllability(driver_c, traffic_c) == expected


@pytest.mark.parametrize(
    "driver_c,traffic_c",
    [
        (None, "C1"),
        ("C1", None),
        (None, None),
        ("", "C1"),
        ("C9", "C1"),   # unknown key → _C_MAP.get returns None
        ("C1", "C9"),
    ],
)
def test_weighted_none_on_missing_or_unknown(driver_c, traffic_c):
    assert RiskAssessmentService._compute_weighted_controllability(driver_c, traffic_c) is None


# =============================================================================
# _resolve_controllability — branches on automation_type
# =============================================================================

@pytest.mark.parametrize("automation_type", _WEIGHTED_TYPES)
def test_resolve_weighted_uses_ceil_mean(svc, automation_type):
    ai = {
        "driver_controllability": "C1",
        "traffic_participant_controllability": "C3",
        "controllability": "C2",
    }
    # ceil((1+3)/2) = 2 → C2
    assert svc._resolve_controllability(ai, automation_type) == "C2"


@pytest.mark.parametrize("automation_type", _WEIGHTED_TYPES)
def test_resolve_weighted_falls_back_when_a_sub_is_missing(svc, automation_type):
    """If either sub-score is missing, the weighted calc returns None and the
    resolver falls back to the flat `controllability` estimate."""
    ai = {
        "driver_controllability": None,
        "traffic_participant_controllability": "C3",
        "controllability": "C2",
    }
    assert svc._resolve_controllability(ai, automation_type) == "C2"


@pytest.mark.parametrize("automation_type", _WEIGHTED_TYPES)
def test_resolve_weighted_none_when_both_subs_and_fallback_missing(svc, automation_type):
    ai = {"driver_controllability": None, "traffic_participant_controllability": None}
    assert svc._resolve_controllability(ai, automation_type) is None


@pytest.mark.parametrize("automation_type", _NOT_IN_VEHICLE)
def test_resolve_not_in_vehicle_prefers_traffic(svc, automation_type):
    ai = {
        "driver_controllability": "C0",
        "traffic_participant_controllability": "C3",
        "controllability": "C1",
    }
    assert svc._resolve_controllability(ai, automation_type) == "C3"


@pytest.mark.parametrize("automation_type", _NOT_IN_VEHICLE)
def test_resolve_not_in_vehicle_falls_back_to_flat(svc, automation_type):
    ai = {
        "driver_controllability": "C0",
        "traffic_participant_controllability": None,
        "controllability": "C1",
    }
    assert svc._resolve_controllability(ai, automation_type) == "C1"


@pytest.mark.parametrize("automation_type", _NOT_IN_VEHICLE)
def test_resolve_not_in_vehicle_none_when_all_missing(svc, automation_type):
    ai = {"driver_controllability": "C0"}
    assert svc._resolve_controllability(ai, automation_type) is None


@pytest.mark.parametrize("automation_type", _DRIVER_TYPES)
def test_resolve_default_prefers_driver(svc, automation_type):
    """Non-autonomous, empty, and unknown types all fall into the driver branch."""
    ai = {
        "driver_controllability": "C2",
        "traffic_participant_controllability": "C3",
        "controllability": "C1",
    }
    assert svc._resolve_controllability(ai, automation_type) == "C2"


@pytest.mark.parametrize("automation_type", _DRIVER_TYPES)
def test_resolve_default_falls_back_to_flat(svc, automation_type):
    ai = {
        "driver_controllability": None,
        "traffic_participant_controllability": "C3",
        "controllability": "C1",
    }
    assert svc._resolve_controllability(ai, automation_type) == "C1"


@pytest.mark.parametrize("automation_type", _DRIVER_TYPES)
def test_resolve_default_none_when_driver_and_flat_missing(svc, automation_type):
    ai = {"traffic_participant_controllability": "C3"}
    assert svc._resolve_controllability(ai, automation_type) is None


# =============================================================================
# _recompute_asil — change/existing precedence, missing-axis guard
# =============================================================================

class _ExistingStub:
    """Minimal stand-in for RiskAssessmentInDB — _recompute_asil reads three attrs."""
    def __init__(self, exposure=None, severity=None, controllability=None):
        self.exposure = exposure
        self.severity = severity
        self.controllability = controllability


def test_recompute_all_three_in_changes():
    changes = {"exposure": "E4", "severity": "S3", "controllability": "C3"}
    out = RiskAssessmentService._recompute_asil(changes, None)
    assert out["asil"] == "ASIL D"   # 4+3+3 = 10


def test_recompute_pulls_missing_axes_from_existing():
    existing = _ExistingStub(exposure="E4", severity="S3", controllability="C1")
    out = RiskAssessmentService._recompute_asil({"severity": "S3"}, existing)
    assert out["asil"] == "ASIL B"   # E4(existing)+S3+C1(existing) = 8


def test_recompute_changes_override_existing():
    existing = _ExistingStub(exposure="E4", severity="S3", controllability="C1")
    out = RiskAssessmentService._recompute_asil({"exposure": "E0"}, existing)
    assert out["asil"] == "QM"       # E0(change)+S3+C1 = 4 → QM


def test_recompute_no_key_when_axis_missing():
    """If any axis is unresolved from both change and existing, no asil is written."""
    existing = _ExistingStub(exposure=None, severity=None, controllability="C1")
    out = RiskAssessmentService._recompute_asil({"severity": "S3"}, existing)
    assert "asil" not in out


def test_recompute_no_key_when_existing_none_and_partial_changes():
    out = RiskAssessmentService._recompute_asil({"severity": "S3"}, None)
    assert "asil" not in out


def test_recompute_s0_flows_through_to_qm():
    """S0 is a truthy string so the axis is 'present' — compute_asil then
    short-circuits it to QM (not dropped as missing)."""
    out = RiskAssessmentService._recompute_asil(
        {"exposure": "E4", "severity": "S0", "controllability": "C3"}, None
    )
    assert out["asil"] == "QM"