# tests/unit/test_change_tracker_pure.py
"""
Pure tests for app/utils/change_tracker.py — the risk-assessment change log.

    _normalize_text      — lower/strip/collapse-space/drop-non-alnum
    _values_differ       — text fields compare NORMALIZED; others compare direct
    _get_existing_value  — dict vs attribute vs None access
    _truncate            — 200-char cap with ellipsis, non-strings pass through
    build_change_entry   — flat tracked fields + nested ac.Y/ac.alpha,
                           cosmetic-rephrase suppression, empty→None return

Key characterized behavior: _normalize_text DROPS punctuation without inserting
a space, so "Rear-end" normalizes to "rearend" (not "rear end"). A hyphen→space
rephrase is therefore a *tracked* change, while pure case/whitespace/trailing-
punctuation edits are not.
"""

import pytest

from app.utils.change_tracker import (
    _normalize_text,
    _values_differ,
    _get_existing_value,
    _truncate,
    build_change_entry,
)


# =============================================================================
# _normalize_text
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, ""),
        ("", ""),
        ("  Hello, World!  ", "hello world"),
        ("S2 — severe (life-threatening)", "s2 severe lifethreatening"),
        ("multiple   spaces\tand\ntabs", "multiple spaces and tabs"),
        ("Café 123!!!", "caf 123"),   # precomposed 'é' dropped, digits kept
    ],
)
def test_normalize_text(raw, expected):
    assert _normalize_text(raw) == expected


def test_normalize_drops_punctuation_without_spacing():
    """Characterization: a hyphen is removed, NOT turned into a space — so
    'Rear-end' collapses to 'rearend'. This is why hyphen↔space differences
    are treated as real changes downstream."""
    assert _normalize_text("Rear-end collision") == "rearend collision"
    assert _normalize_text("rear end collision") == "rear end collision"


# =============================================================================
# _values_differ
# =============================================================================

@pytest.mark.parametrize(
    "old,new,field",
    [
        (None, None, "severity"),
        (None, "", "severity"),
        ("", None, "hazardous_event"),
    ],
)
def test_values_differ_both_empty_is_no_change(old, new, field):
    assert _values_differ(old, new, field) is False


@pytest.mark.parametrize(
    "old,new,field",
    [
        ("The Car Brakes.", "the car brakes", "hazardous_event"),
        ("The car brakes suddenly.", "the CAR brakes  suddenly", "safety_goal"),
    ],
)
def test_values_differ_text_ignores_cosmetic(old, new, field):
    """Text fields normalize before comparing — case, trailing punctuation, and
    whitespace collapsing are not real changes."""
    assert _values_differ(old, new, field) is False


def test_values_differ_text_hyphen_to_space_is_a_change():
    """Because normalization strips (not spaces) punctuation, a hyphen→space
    edit produces different normalized text → counts as a change."""
    assert _values_differ("Rear-end collision", "rear end collision", "hazardous_event") is True


def test_values_differ_text_real_change():
    assert _values_differ("car brakes", "car accelerates", "hazardous_event") is True


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("S1", "S2", True),
        ("S2", "S2", False),
        ("QM", "qm", True),    # non-text field → direct compare, case matters
    ],
)
def test_values_differ_non_text_direct_compare(old, new, expected):
    assert _values_differ(old, new, "severity" if old.startswith("S") else "asil") is expected


@pytest.mark.parametrize(
    "old,new,expected",
    [
        (True, False, True),
        (False, False, False),
        (True, True, False),
    ],
)
def test_values_differ_bool_direct(old, new, expected):
    assert _values_differ(old, new, "not_applicable") is expected


@pytest.mark.parametrize(
    "old,new",
    [(None, "S2"), ("S2", None)],
)
def test_values_differ_none_vs_value_is_change(old, new):
    """Only the both-empty case is suppressed; None↔value is a real change."""
    assert _values_differ(old, new, "severity") is True


# =============================================================================
# _get_existing_value
# =============================================================================

def test_get_existing_none():
    assert _get_existing_value(None, "severity") is None


def test_get_existing_from_dict():
    assert _get_existing_value({"severity": "S2"}, "severity") == "S2"
    assert _get_existing_value({"severity": "S2"}, "missing") is None


def test_get_existing_from_object():
    class Obj:
        severity = "S3"
    assert _get_existing_value(Obj(), "severity") == "S3"
    assert _get_existing_value(Obj(), "missing") is None


# =============================================================================
# _truncate
# =============================================================================

def test_truncate_short_unchanged():
    assert _truncate("short") == "short"


def test_truncate_non_string_passes_through():
    assert _truncate(12345) == 12345
    assert _truncate(None) is None


def test_truncate_long_string():
    result = _truncate("x" * 250)
    assert len(result) == 201   # 200 chars + ellipsis
    assert result.endswith("…")


def test_truncate_exactly_at_limit_unchanged():
    assert _truncate("x" * 200) == "x" * 200


# =============================================================================
# build_change_entry
# =============================================================================

def test_build_flat_change():
    entry = build_change_entry({"severity": "S1"}, {"severity": "S2"}, "u", "manual_edit")
    assert entry is not None
    assert entry["user"] == "u"
    assert entry["trigger"] == "manual_edit"
    assert entry["changes"] == [{"field": "severity", "from": "S1", "to": "S2"}]


def test_build_ignores_cosmetic_text_rephrase():
    entry = build_change_entry(
        {"hazardous_event": "The car brakes."},
        {"hazardous_event": "the car brakes"},
        "u", "t",
    )
    assert entry is None


def test_build_ignores_untracked_field():
    """exposure is not in _TRACKED_FIELDS → no entry even though it changed."""
    entry = build_change_entry({"exposure": "E1"}, {"exposure": "E4"}, "u", "t")
    assert entry is None


def test_build_nested_ac_fields():
    entry = build_change_entry(
        {"ac": {"Y": 10, "alpha": 0.95}},
        {"ac": {"Y": 20, "alpha": 0.99}},
        "u", "ac_y_change",
    )
    assert {c["field"] for c in entry["changes"]} == {"ac.Y", "ac.alpha"}


def test_build_ac_unchanged_returns_none():
    entry = build_change_entry({"ac": {"Y": 10}}, {"ac": {"Y": 10}}, "u", "t")
    assert entry is None


def test_build_ac_none_in_changes_skips_ac_block():
    """new_changes['ac'] is None → the ac diff branch is skipped entirely."""
    entry = build_change_entry({"ac": {"Y": 10}}, {"ac": None}, "u", "t")
    assert entry is None


def test_build_from_object_existing():
    class Existing:
        severity = "S1"
        ac = {"Y": 5}
    entry = build_change_entry(
        Existing(), {"severity": "S3", "ac": {"Y": 10}}, "sys", "generate_all"
    )
    assert {c["field"] for c in entry["changes"]} == {"severity", "ac.Y"}


def test_build_truncates_long_values():
    entry = build_change_entry(
        {"hazardous_event": "a" * 300},
        {"hazardous_event": "b" * 300},
        "u", "t",
    )
    change = entry["changes"][0]
    assert len(change["from"]) == 201
    assert len(change["to"]) == 201


def test_build_none_to_value_logged():
    entry = build_change_entry({"severity": None}, {"severity": "S2"}, "u", "t")
    assert entry["changes"] == [{"field": "severity", "from": None, "to": "S2"}]


def test_build_multiple_fields():
    entry = build_change_entry(
        {"severity": "S1", "controllability": "C1", "asil": "QM"},
        {"severity": "S2", "controllability": "C3", "asil": "ASIL C"},
        "u", "t",
    )
    assert len(entry["changes"]) == 3