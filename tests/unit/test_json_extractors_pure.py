# tests/unit/test_json_extractors_pure.py
"""
Pure tests for the remaining JSON extractors and prompt-block formatters.

Four extractor variants exist across the codebase; text_quality's
_extract_balanced_json_object is covered in test_text_quality_pure.py and
acceptance_criteria_service._extract_json in test_ac_formula_pure.py. This file
covers the last three plus the shared prompt builders:

    hara_mapping._extract_json_object      (find/rfind '{' '}', end <= start guard)
    hara_mapping._extract_json_array       (find/rfind '[' ']')
    risk_assessment_service._extract_json  (same as object, end < start guard)
    hara_mapping._group_functions          (snake/camel field fallback + dedup)
    hara_mapping._format_function_block
    hara_mapping._format_vehicle_block
    hara_mapping._format_assumptions_block

All module-level and client-free — the routers/services import AsyncAnthropic
but never construct it at import time.
"""

import json

import pytest

from app.api.v1.hara_mapping import (
    _extract_json_object,
    _extract_json_array,
    _group_functions,
    _format_function_block,
    _format_vehicle_block,
    _format_assumptions_block,
    _CONFIDENCE_MAP,
)
from app.services.risk_assessment_service import _extract_json as _ra_extract_json


# =============================================================================
# _extract_json_object
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a":1}', {"a": 1}),
        ('```json\n{"a":1}\n```', {"a": 1}),
        ('```\n{"a":1}\n```', {"a": 1}),
        ('pre {"a":1} post', {"a": 1}),
        ('{"a":{"b":2}}', {"a": {"b": 2}}),
        ("{}", {}),
    ],
)
def test_extract_object_happy(raw, expected):
    assert _extract_json_object(raw) == expected


@pytest.mark.parametrize("raw", ["no braces", "", "}{"])
def test_extract_object_raises_on_no_object(raw):
    """'}{' → start=1, end=0 → end <= start → ValueError."""
    with pytest.raises(ValueError):
        _extract_json_object(raw)


def test_extract_object_malformed_inner_raises_jsondecode():
    with pytest.raises(json.JSONDecodeError):
        _extract_json_object('{"a": }')


# =============================================================================
# _extract_json_array
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("[1,2,3]", [1, 2, 3]),
        ('```json\n[{"x":1}]\n```', [{"x": 1}]),
        ("```\n[]\n```", []),
        ("pre [1,2] post", [1, 2]),
        ('[{"a":1},{"b":2}]', [{"a": 1}, {"b": 2}]),
    ],
)
def test_extract_array_happy(raw, expected):
    assert _extract_json_array(raw) == expected


@pytest.mark.parametrize("raw", ["no brackets", "", "]["])
def test_extract_array_raises_on_no_array(raw):
    with pytest.raises(ValueError):
        _extract_json_array(raw)


def test_extract_array_trailing_comma_raises_jsondecode():
    with pytest.raises(json.JSONDecodeError):
        _extract_json_array("[1,]")


# =============================================================================
# risk_assessment_service._extract_json  (the end < start variant)
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"not_applicable": true}', {"not_applicable": True}),
        ('```json\n{"severity":"S2"}\n```', {"severity": "S2"}),
        ('reasoning... {"a":1}', {"a": 1}),
        ("{}", {}),
    ],
)
def test_ra_extract_happy(raw, expected):
    assert _ra_extract_json(raw) == expected


@pytest.mark.parametrize("raw", ["no obj", "", "}{"])
def test_ra_extract_raises_on_no_object(raw):
    with pytest.raises(ValueError):
        _ra_extract_json(raw)


def test_object_and_ra_extractors_are_behaviorally_equivalent():
    """The two variants differ only in the guard operator (end <= start vs
    end < start). end == start is impossible ('{' and '}' can't share an index),
    so the operators never diverge in practice — they are the same function.
    Pinned so nobody 'fixes' a difference that doesn't exist."""
    for raw in ['{"a":1}', '```json\n{"x":2}\n```', "{}", 'pre {"k":3} post']:
        assert _extract_json_object(raw) == _ra_extract_json(raw)
    for bad in ["no braces", "", "}{"]:
        with pytest.raises(ValueError):
            _extract_json_object(bad)
        with pytest.raises(ValueError):
            _ra_extract_json(bad)


# =============================================================================
# _group_functions — snake_case / camelCase fallback + dedup
# =============================================================================

def test_group_functions_snake_case_with_dedup():
    links = [
        {"function_name": "AEB", "guideword_name": "LATE"},
        {"function_name": "AEB", "guideword_name": "NO"},
        {"function_name": "AEB", "guideword_name": "LATE"},   # duplicate guideword
        {"function_name": "LKA", "guideword_name": "MORE"},
    ]
    assert _group_functions(links) == {"AEB": ["LATE", "NO"], "LKA": ["MORE"]}


def test_group_functions_camel_case_fallback():
    links = [{"functionName": "ACC", "guidewordName": "LESS"}]
    assert _group_functions(links) == {"ACC": ["LESS"]}


def test_group_functions_skips_incomplete_entries():
    links = [
        {"function_name": "X"},                          # no guideword
        {"guideword_name": "Y"},                         # no function
        {"function_name": "", "guideword_name": "Z"},    # empty function
        {"function_name": "OK", "guideword_name": "G"},
    ]
    assert _group_functions(links) == {"OK": ["G"]}


@pytest.mark.parametrize("empty", [[], None])
def test_group_functions_empty(empty):
    assert _group_functions(empty) == {}


# =============================================================================
# _format_function_block
# =============================================================================

def test_format_function_block_empty():
    assert _format_function_block({}) == ""


def test_format_function_block_content():
    block = _format_function_block({"AEB": ["LATE", "NO"]})
    assert "1 unique function" in block
    assert "Function: AEB" in block
    assert "guideword): LATE" in block
    assert "guideword): NO" in block


# =============================================================================
# _format_vehicle_block
# =============================================================================

@pytest.mark.parametrize("vehicle_info", [{}, None])
def test_format_vehicle_block_empty_no_automation(vehicle_info):
    assert _format_vehicle_block(vehicle_info, "") == ""


def test_format_vehicle_block_automation_only():
    assert (
        _format_vehicle_block({}, "driver_in_vehicle_autonomous")
        == "\nAutomation Type: driver_in_vehicle_autonomous"
    )


def test_format_vehicle_block_full():
    vi = {
        "vehicle_type": "passenger_car",
        "max_speed": 180,
        "max_acceleration": 5,
        "max_deceleration": 9,
        "steering_capability": {"steering_angle_deg": 40, "velocity_ms": 10},
    }
    block = _format_vehicle_block(vi, "auto_x")
    assert "Vehicle Type: passenger_car" in block
    assert "Max Speed: 180 km/h" in block
    assert "Max Acceleration: 5 m/s²" in block
    assert "Max Deceleration: 9 m/s²" in block
    assert "Max Steering Angle: 40°" in block
    assert "Steering Reference Velocity: 10 m/s" in block
    assert block.endswith("Automation Type: auto_x")


def test_format_vehicle_block_none_steering_no_crash():
    block = _format_vehicle_block(
        {"vehicle_type": "motorcycle", "steering_capability": None}, ""
    )
    assert "Vehicle Type: motorcycle" in block
    assert "Steering" not in block


def test_format_vehicle_block_zero_values_included():
    """0 is `is not None`, so a zero max_speed/acceleration is still rendered —
    guards against a truthiness bug dropping legitimate zeros."""
    block = _format_vehicle_block({"max_speed": 0, "max_acceleration": 0}, "")
    assert "Max Speed: 0 km/h" in block
    assert "Max Acceleration: 0 m/s²" in block


# =============================================================================
# _format_assumptions_block
# =============================================================================

@pytest.mark.parametrize("empty", [[], None])
def test_format_assumptions_block_empty(empty):
    assert _format_assumptions_block(empty) == ""


def test_format_assumptions_block_content():
    block = _format_assumptions_block([
        {"assumption_id": "AS-001", "description": "highway only"},
        {"description": "no id here"},   # missing id → '?'
    ])
    assert "[AS-001] highway only" in block
    assert "[?] no id here" in block


# =============================================================================
# _CONFIDENCE_MAP
# =============================================================================

def test_confidence_map_is_exact():
    assert _CONFIDENCE_MAP == {"h": "high", "m": "medium", "l": "low"}
    
# =============================================================================
# COVERAGE-LIFT — _build_sotif_diff_mapping_prompt (pure prompt builder)
# =============================================================================

from app.api.v1.hara_mapping import _build_sotif_diff_mapping_prompt as _bsd


def _scen(sid, **over):
    base = dict(id=sid, type="highway", exposure="E4", description=f"scenario {sid}")
    base.update(over)
    return base


def test_sotif_diff_prompt_includes_mapped_and_unmapped_sections():
    scenarios = [_scen("s1"), _scen("s2"), _scen("s3")]
    out = _bsd(
        hazard_id="H001", hazard_name="Accel", hazard_description="unintended accel",
        function_guideword_links=[{"function_name": "AEB", "guideword_name": "LATE"}],
        scenarios=scenarios,
        currently_mapped_ids={"s1"},          # s1 mapped, s2/s3 unmapped
        vehicle_info={"vehicle_type": "passenger_car", "max_speed": 180},
        automation_type="driver_in_vehicle_autonomous",
        assumptions=[{"description": "Highway only"}],
    )
    assert "H001" in out
    assert "Currently Mapped (1):" in out       # the mapped-present branch
    assert "[MAPPED] s1" in out
    assert "Unmapped (2):" in out               # the unmapped branch
    assert "s2" in out and "s3" in out


def test_sotif_diff_prompt_no_mapped_scenarios_branch():
    """currently_mapped_ids empty → the 'Currently Mapped: None' else-branch."""
    scenarios = [_scen("s1"), _scen("s2")]
    out = _bsd(
        hazard_id="H002", hazard_name="Brake", hazard_description="",
        function_guideword_links=[],
        scenarios=scenarios,
        currently_mapped_ids=set(),             # nothing mapped
        vehicle_info={}, automation_type="", assumptions=[],
    )
    assert "Currently Mapped: None" in out      # the else-branch
    assert "Unmapped (2):" in out