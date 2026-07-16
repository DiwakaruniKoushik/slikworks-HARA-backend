# tests/unit/test_verification_pure.py
"""
Pure tests for the deterministic helpers in app/services/verification_service.py.

Module-level functions (_shorten, _truncate_log) are imported directly. The two
pure METHODS (_sanitize_stage3_patch, _apply_median_to_cluster) live on
VerificationService, whose __init__ builds Mongo collections + sub-services — so
we reach them via object.__new__ (they read only their args + class constants,
never self-state). The LLM stages and Mongo sweeps are covered at the
integration tier.

Covered:
    _shorten                  — non-str→"", strip, ≤limit passthrough, ellipsis
    _truncate_log             — 200-char cap, non-str passthrough
    _sanitize_stage3_patch    — allow-list, score validity, no-op-if-unchanged,
                                not_applicable True-only, text strip/drop-empty
    _apply_median_to_cluster  — median pull, tie-break-high, rationale note,
                                n<2 / invalid / missing-doc / all-equal guards
"""

from collections import defaultdict

import pytest

from app.services.verification_service import (
    VerificationService,
    _shorten,
    _truncate_log,
)


@pytest.fixture(scope="module")
def svc() -> VerificationService:
    """VerificationService without __init__ — safe because the methods under
    test read only their arguments and class-level constants."""
    return object.__new__(VerificationService)


_SEV_ORDER = ["S0", "S1", "S2", "S3"]
_CTL_ORDER = ["C0", "C1", "C2", "C3"]


# =============================================================================
# _shorten
# =============================================================================

@pytest.mark.parametrize(
    "text,limit,expected",
    [
        (None, 10, ""),
        (123, 10, ""),           # non-str → ""
        ("  hi  ", 10, "hi"),    # stripped
        ("short", 10, "short"),
        ("x" * 10, 10, "x" * 10),      # exactly at limit → unchanged
        ("abcdefghijk", 10, "abcdefghi…"),   # 11 chars → limit-1 + ellipsis
    ],
)
def test_shorten(text, limit, expected):
    assert _shorten(text, limit) == expected


def test_shorten_result_length_capped_at_limit():
    assert len(_shorten("abcdefghijk", 10)) == 10


# =============================================================================
# _truncate_log
# =============================================================================

def test_truncate_log_short_unchanged():
    assert _truncate_log("short") == "short"


def test_truncate_log_non_string_passthrough():
    assert _truncate_log(42) == 42
    assert _truncate_log(None) is None


def test_truncate_log_long():
    result = _truncate_log("x" * 250)
    assert len(result) == 201
    assert result.endswith("…")


def test_truncate_log_exactly_at_limit():
    assert _truncate_log("x" * 200) == "x" * 200


# =============================================================================
# _sanitize_stage3_patch
# =============================================================================

def test_sanitize_valid_severity_change(svc):
    existing = {"severity": "S1", "controllability": "C1"}
    assert svc._sanitize_stage3_patch({"severity": "S3"}, existing) == {"severity": "S3"}


def test_sanitize_severity_unchanged_dropped(svc):
    existing = {"severity": "S1"}
    assert svc._sanitize_stage3_patch({"severity": "S1"}, existing) == {}


def test_sanitize_invalid_severity_dropped(svc):
    existing = {"severity": "S1"}
    assert svc._sanitize_stage3_patch({"severity": "S9"}, existing) == {}


def test_sanitize_valid_controllability_change(svc):
    existing = {"controllability": "C1"}
    assert svc._sanitize_stage3_patch({"controllability": "C3"}, existing) == {"controllability": "C3"}


def test_sanitize_controllability_unchanged_dropped(svc):
    existing = {"controllability": "C1"}
    assert svc._sanitize_stage3_patch({"controllability": "C1"}, existing) == {}


def test_sanitize_drops_violation_summary(svc):
    existing = {"severity": "S1"}
    out = svc._sanitize_stage3_patch({"violation_summary": "blah", "severity": "S2"}, existing)
    assert out == {"severity": "S2"}


def test_sanitize_drops_unknown_field(svc):
    existing = {"severity": "S1"}
    assert svc._sanitize_stage3_patch({"asil": "ASIL D"}, existing) == {}


def test_sanitize_not_applicable_true_kept_false_dropped(svc):
    existing = {"severity": "S1"}
    assert svc._sanitize_stage3_patch({"not_applicable": True}, existing) == {"not_applicable": True}
    assert svc._sanitize_stage3_patch({"not_applicable": False}, existing) == {}


def test_sanitize_text_field_stripped_and_empty_dropped(svc):
    existing = {"severity": "S1"}
    assert svc._sanitize_stage3_patch({"severity_rationale": "  because  "}, existing) == {
        "severity_rationale": "because"
    }
    assert svc._sanitize_stage3_patch({"severity_rationale": "   "}, existing) == {}


def test_sanitize_allowed_text_fields(svc):
    existing = {}
    assert svc._sanitize_stage3_patch({"not_applicable_reason": "contradicts A1"}, existing) == {
        "not_applicable_reason": "contradicts A1"
    }
    assert svc._sanitize_stage3_patch({"hazardous_event": "new event"}, existing) == {
        "hazardous_event": "new event"
    }


def test_sanitize_mixed_patch(svc):
    existing = {"severity": "S1", "controllability": "C1"}
    out = svc._sanitize_stage3_patch(
        {
            "severity": "S3",
            "controllability": "C2",
            "violation_summary": "x",
            "foo": "bar",
            "not_applicable": False,
        },
        existing,
    )
    assert out == {"severity": "S3", "controllability": "C2"}


# =============================================================================
# _apply_median_to_cluster
# =============================================================================

def test_median_pulls_outlier_to_cluster_median(svc):
    """Ranks [S1,S3,S3] → sorted [1,3,3], median index 1 → S3. The S1 row moves;
    the two S3 rows already match and are untouched."""
    patches = defaultdict(dict)
    eligible = {
        "a": {"severity": "S1", "severity_rationale": "orig a"},
        "b": {"severity": "S3", "severity_rationale": ""},
        "c": {"severity": "S3"},
    }
    svc._apply_median_to_cluster(["a", "b", "c"], "severity", _SEV_ORDER, eligible, patches)
    assert patches["a"]["severity"] == "S3"
    assert patches["a"]["severity_rationale"].startswith("[Stage 4 — adjusted to S3")
    assert "Original: orig a" in patches["a"]["severity_rationale"]
    assert "b" not in patches
    assert "c" not in patches


def test_median_note_without_original_rationale(svc):
    """When the adjusted row had no prior rationale, the note has no 'Original:'."""
    patches = defaultdict(dict)
    eligible = {"x": {"severity": "S0"}, "y": {"severity": "S2"}, "z": {"severity": "S2"}}
    svc._apply_median_to_cluster(["x", "y", "z"], "severity", _SEV_ORDER, eligible, patches)
    assert patches["x"]["severity"] == "S2"
    note = patches["x"]["severity_rationale"]
    assert note.endswith("similar rows in the analysis.]")
    assert "Original:" not in note


def test_median_no_op_when_fewer_than_two_valid(svc):
    patches = defaultdict(dict)
    svc._apply_median_to_cluster(["only"], "severity", _SEV_ORDER, {"only": {"severity": "S2"}}, patches)
    assert len(patches) == 0


def test_median_excludes_invalid_values(svc):
    """A row with an unrecognized score doesn't count toward the median; if that
    leaves fewer than 2 valid rows, the cluster is a no-op."""
    patches = defaultdict(dict)
    eligible = {"a": {"severity": "S9"}, "b": {"severity": "S3"}}
    svc._apply_median_to_cluster(["a", "b"], "severity", _SEV_ORDER, eligible, patches)
    assert len(patches) == 0


def test_median_even_count_ties_high(svc):
    """Even-sized cluster [C1,C3] → sorted [1,3], median index 1 → C3 (upper),
    i.e. the conservative direction for a safety score."""
    patches = defaultdict(dict)
    eligible = {"a": {"controllability": "C1"}, "b": {"controllability": "C3"}}
    svc._apply_median_to_cluster(["a", "b"], "controllability", _CTL_ORDER, eligible, patches)
    assert patches["a"]["controllability"] == "C3"
    assert patches["a"]["controllability_rationale"].startswith("[Stage 4")
    assert "b" not in patches


def test_median_skips_missing_doc(svc):
    """An id present in the cluster list but absent from eligible_by_id is
    silently skipped (both for the median calc and the write pass)."""
    patches = defaultdict(dict)
    eligible = {"a": {"severity": "S1"}, "b": {"severity": "S3"}}
    svc._apply_median_to_cluster(["a", "b", "ghost"], "severity", _SEV_ORDER, eligible, patches)
    assert patches["a"]["severity"] == "S3"
    assert "ghost" not in patches


def test_median_all_equal_is_no_op(svc):
    """Every row already equals the median → no patches written."""
    patches = defaultdict(dict)
    eligible = {"a": {"severity": "S2"}, "b": {"severity": "S2"}, "c": {"severity": "S2"}}
    svc._apply_median_to_cluster(["a", "b", "c"], "severity", _SEV_ORDER, eligible, patches)
    assert len(patches) == 0