# tests/unit/test_ac_formula_pure.py
"""
Pure tests for the acceptance-criteria formula helpers in
app/services/acceptance_criteria_service.py.

Module-level, client-free (AsyncAnthropic is only constructed inside
_get_client at runtime), so these import and run with no key / no DB.

Covered:
    _S_TO_Y          — ISO 21448 Annex C severity → safety-margin table
    _compute_formula — AH = 1/(B·Y), T = round(-ln(1-α)/AH)
    _ac_to_api       — snake→camel field mapping + α default
    _extract_json    — fenced / preamble / nested / error paths

T is asserted against the algebraic identity round(-ln(1-α)·B·Y), never a
magic number — so the expected value is derived, not transcribed.
"""

import json
import math

import pytest

from app.services.acceptance_criteria_service import (
    _S_TO_Y,
    _ALPHA,
    _compute_formula,
    _ac_to_api,
    _extract_json,
)


# =============================================================================
# _S_TO_Y — ISO 21448 Annex C safety-margin table
# =============================================================================

def test_s_to_y_table_is_exact():
    assert _S_TO_Y == {"S0": 2, "S1": 5, "S2": 10, "S3": 20}


def test_default_alpha_is_095():
    assert _ALPHA == 0.95


# =============================================================================
# _compute_formula — AH = 1/(B·Y),  T = round(-ln(1-α)/AH)
# =============================================================================

@pytest.mark.parametrize(
    "b_km,y",
    [
        (1_000_000, 10),
        (500_000, 5),
        (2_000_000, 20),
        (750_000, 2),
        (1, 1),
    ],
)
def test_ah_is_reciprocal_of_b_times_y(b_km, y):
    ah, _ = _compute_formula(b_km, y)
    assert ah == 1.0 / (b_km * y)


@pytest.mark.parametrize(
    "b_km,y,alpha",
    [
        (1_000_000, 10, 0.95),
        (500_000, 5, 0.95),
        (2_000_000, 20, 0.99),
        (750_000, 2, 0.90),
    ],
)
def test_t_matches_algebraic_identity(b_km, y, alpha):
    """T = round(-ln(1-α)/AH) with AH = 1/(B·Y) simplifies to
    round(-ln(1-α)·B·Y). Assert against the derived identity, not a constant."""
    _, t = _compute_formula(b_km, y, alpha)
    assert t == round(-math.log(1 - alpha) * b_km * y)


def test_t_default_alpha_anchor():
    """Concrete anchor at the default α: B=1e6, Y=10 → T ≈ 29.96M km."""
    _, t = _compute_formula(1_000_000, 10)
    assert t == round(-math.log(1 - 0.95) * 1_000_000 * 10)
    assert t == 29_957_323


def test_t_increases_with_alpha():
    """Higher confidence α demands a longer target distance T."""
    _, t_low = _compute_formula(1_000_000, 10, 0.90)
    _, t_high = _compute_formula(1_000_000, 10, 0.99)
    assert t_high > t_low


def test_t_increases_with_y():
    """A larger safety margin Y lowers AH and raises T."""
    _, t_y5 = _compute_formula(1_000_000, 5)
    _, t_y20 = _compute_formula(1_000_000, 20)
    assert t_y20 > t_y5


# =============================================================================
# _ac_to_api — snake_case subdoc → camelCase API view
# =============================================================================

def test_ac_to_api_full_mapping():
    ac = {
        "B_km": 123, "Y": 10, "Y_system": 10, "AH": 1e-7,
        "alpha": 0.99, "T_km": 555, "s_rating": "S2",
        "generated_at": "2026-01-01",
    }
    assert _ac_to_api(ac) == {
        "B_km": 123, "Y": 10, "Y_system": 10, "AH": 1e-7,
        "alpha": 0.99, "T_km": 555, "sRating": "S2",
        "generatedAt": "2026-01-01",
    }


def test_ac_to_api_alpha_defaults_when_absent():
    api = _ac_to_api({"B_km": 1, "Y": 2, "Y_system": 2, "AH": 0.5, "T_km": 3})
    assert api["alpha"] == _ALPHA


def test_ac_to_api_optional_fields_none_when_absent():
    api = _ac_to_api({"B_km": 1, "Y": 2, "Y_system": 2, "AH": 0.5, "T_km": 3})
    assert api["sRating"] is None
    assert api["generatedAt"] is None


# =============================================================================
# _extract_json — tolerant object extraction
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"crash_type":"rear_end"}', {"crash_type": "rear_end"}),
        ('```json\n{"a":1}\n```', {"a": 1}),
        ('```\n{"a":1}\n```', {"a": 1}),
        ('Here you go: {"a":1, "b":2} done.', {"a": 1, "b": 2}),
        ('prefix {"a":{"b":2}} suffix', {"a": {"b": 2}}),
        ("{}", {}),
    ],
)
def test_extract_json_happy_paths(raw, expected):
    assert _extract_json(raw) == expected


@pytest.mark.parametrize("raw", ["no braces here", "", "}{"])
def test_extract_json_raises_on_no_object(raw):
    """No braces, or a closing-before-opening ('}{') → ValueError.
    ('}{' gives start=1, end=0 → end < start → guard fires.)"""
    with pytest.raises(ValueError):
        _extract_json(raw)


def test_extract_json_raises_on_malformed_inner():
    """Balanced braces but invalid JSON inside → JSONDecodeError
    (a ValueError subclass, so callers catching ValueError still handle it)."""
    with pytest.raises(json.JSONDecodeError):
        _extract_json('{"a": }')