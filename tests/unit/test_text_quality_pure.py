# tests/unit/test_text_quality_pure.py
"""
Pure tests for the deterministic text helpers in app/services/text_quality.py.

No DB, no LLM — the grammar/assumption/consistency LLM functions in this module
are covered later at the integration tier. Here we pin the three pure passes:

    expand_abbreviations_in_text  — first-use, cross-call dedup, already-present
                                    skip, word-boundary safety (AD vs ADAS)
    convert_imperial_to_metric    — all 7 unit rules, disambiguation guards,
                                    and the stated idempotency contract
    _fmt_value                    — trailing-.0 trimming (incl. banker's rounding)
    _extract_balanced_json_object — brace-walk state machine: CoT leak,
                                    string-literal braces, escapes, truncation
"""

import json

import pytest

from app.services.text_quality import (
    expand_abbreviations_in_text,
    convert_imperial_to_metric,
    _fmt_value,
    _extract_balanced_json_object,
    AUTOMOTIVE_ABBREVIATIONS,
)


# =============================================================================
# expand_abbreviations_in_text
# =============================================================================

def test_expand_first_use():
    seen: set = set()
    out, expanded = expand_abbreviations_in_text("The ECU failed", seen)
    assert out == "The Electronic Control Unit (ECU) failed"
    assert expanded == ["ECU"]
    assert "ECU" in seen


def test_expand_only_first_occurrence():
    """count=1 — the second ECU in the same string is left untouched."""
    seen: set = set()
    out, _ = expand_abbreviations_in_text("ECU and ECU again", seen)
    assert out == "Electronic Control Unit (ECU) and ECU again"


def test_expand_dedup_across_calls_via_shared_set():
    """The already_expanded set is mutated and carried across calls, enforcing
    'expand once per scope'."""
    seen: set = set()
    expand_abbreviations_in_text("ECU one", seen)
    out, expanded = expand_abbreviations_in_text("ECU two", seen)
    assert out == "ECU two"
    assert expanded == []


def test_expand_skips_when_expansion_already_present():
    """If the full expansion text is already in the string, mark the abbr as
    handled (so later refs don't expand) but change nothing now."""
    seen: set = set()
    text = "Electronic Control Unit (ECU) is here"
    out, expanded = expand_abbreviations_in_text(text, seen)
    assert out == text
    assert expanded == []
    assert "ECU" in seen


def test_expand_respects_word_boundaries():
    """'AD' must not fire inside 'ADAS' — the negative-lookaround guards it.
    'ADAS' itself is a known abbreviation and does expand."""
    seen: set = set()
    out, _ = expand_abbreviations_in_text("ADAS and RADAR", seen)
    assert "Advanced Driver Assistance Systems (ADAS)" in out
    assert "Automated Driving" not in out   # 'AD' did not fire inside ADAS/RADAR


def test_expand_multiple_distinct_abbrevs_one_call():
    seen: set = set()
    out, expanded = expand_abbreviations_in_text("ECU and AEB", seen)
    assert "Electronic Control Unit (ECU)" in out
    assert "Autonomous Emergency Braking (AEB)" in out
    assert set(expanded) == {"ECU", "AEB"}


@pytest.mark.parametrize("empty", ["", None])
def test_expand_empty_or_none(empty):
    assert expand_abbreviations_in_text(empty, set()) == ("", [])


def test_abbreviation_dict_values_are_nonempty():
    """Every abbreviation maps to a non-empty expansion — guards a typo'd entry
    producing a '() (ABBR)' artifact."""
    assert all(v.strip() for v in AUTOMOTIVE_ABBREVIATIONS.values())


# =============================================================================
# _fmt_value
# =============================================================================

@pytest.mark.parametrize(
    "value,expected",
    [
        (5.0, "5"),
        (5.04, "5"),      # rounds to 5.0 → int form
        (5.06, "5.1"),
        (0.0, "0"),
        (96.5206, "96.5"),
        (-3.25, "-3.2"),  # banker's rounding: round(-3.25, 1) == -3.2
    ],
)
def test_fmt_value(value, expected):
    assert _fmt_value(value) == expected


# =============================================================================
# convert_imperial_to_metric — one test per unit rule
# =============================================================================

@pytest.mark.parametrize(
    "text,fragment",
    [
        ("Speed 60 mph limit", "96.6 km/h"),        # 60 * 1.609344
        ("Drove 10 miles today", "16.1 km"),        # 10 * 1.609344
        ("Gap of 10 ft", "3 m"),                    # 10 * 0.3048 = 3.048 → 3
        ("A 2 inch gap", "5.1 cm"),                 # 2 * 2.54
        ("Load 10 lbs here", "4.5 kg"),             # 10 * 0.453592
        ("Pressure 30 psi", "2.1 bar"),             # 30 * 0.0689476
        ("Temp 32 °F outside", "0 °C"),             # (32-32)*5/9
        ("Boiling at 212 °F", "100 °C"),            # (212-32)*5/9
    ],
)
def test_convert_each_unit(text, fragment):
    out, count = convert_imperial_to_metric(text)
    assert fragment in out
    assert count >= 1


def test_convert_miles_per_hour_goes_to_kmh_not_km():
    """'miles per hour' must be caught by the mph rule; the bare-miles rule has a
    (?!\\s*per) guard so it doesn't also fire."""
    out, _ = convert_imperial_to_metric("60 miles per hour")
    assert "96.6 km/h" in out
    assert "km/h" in out and "96.6 km " not in out


def test_convert_in_the_guard():
    """The inches rule's (?!\\s*the) lookahead blocks 'in the' (a preposition),
    so '5 in the road' is left alone."""
    out, count = convert_imperial_to_metric("5 in the road")
    assert out == "5 in the road"
    assert count == 0


def test_convert_in_guard_is_narrow():
    """Characterization: the guard only blocks the literal word 'the'. Other
    prepositional uses like 'in total' are NOT guarded and DO convert. This
    documents current behavior, not an endorsement of it."""
    out, count = convert_imperial_to_metric("5 in total")
    assert count == 1
    assert "12.7 cm total" in out   # 5 * 2.54


def test_convert_no_units_unchanged():
    out, count = convert_imperial_to_metric("No units in this sentence")
    assert count == 0
    assert out == "No units in this sentence"


def test_convert_counts_multiple_units():
    out, count = convert_imperial_to_metric("60 mph over 10 ft at 30 psi")
    assert count == 3
    assert "96.6 km/h" in out and "3 m" in out and "2.1 bar" in out


def test_convert_is_idempotent():
    """Running the conversion twice equals running it once — a metric string has
    no imperial units left to match."""
    once, _ = convert_imperial_to_metric("60 mph and 10 ft and 32 °F")
    twice, second_count = convert_imperial_to_metric(once)
    assert twice == once
    assert second_count == 0


@pytest.mark.parametrize("empty", ["", None])
def test_convert_empty_or_none(empty):
    assert convert_imperial_to_metric(empty) == ("", 0)


# =============================================================================
# _extract_balanced_json_object — brace-walk state machine
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a":1}', '{"a":1}'),
        ('```json\n{"a":1}\n```', '{"a":1}'),
        ('```\n{"a":1}\n```', '{"a":1}'),
        ('{"a":{"b":{"c":1}}}', '{"a":{"b":{"c":1}}}'),
        ('Result: {"x":1} end', '{"x":1}'),
    ],
)
def test_extract_happy_paths(raw, expected):
    assert _extract_balanced_json_object(raw) == expected


def test_extract_returns_first_object_on_cot_leak():
    """Chain-of-thought leak: valid object followed by prose — return only the
    first balanced object, dropping the trailing commentary."""
    raw = '{"severity":"S2"} Wait, actually that should be S3...'
    assert _extract_balanced_json_object(raw) == '{"severity":"S2"}'


def test_extract_ignores_braces_inside_strings():
    """Braces that appear inside a JSON string literal must not affect depth."""
    raw = '{"note":"this } is not a close { brace"}'
    assert _extract_balanced_json_object(raw) == raw


def test_extract_handles_escaped_quotes():
    """An escaped quote inside a string does not prematurely end string state."""
    raw = '{"q":"she said \\"hi\\" today"}'
    assert _extract_balanced_json_object(raw) == raw


def test_extract_none_on_truncation():
    """Braces never balance (mid-stream cutoff) → None, not a partial string."""
    assert _extract_balanced_json_object('{"a": {"b": 1}') is None


@pytest.mark.parametrize("raw", ["no json here", ""])
def test_extract_none_when_no_object(raw):
    assert _extract_balanced_json_object(raw) is None


def test_extracted_candidates_parse_as_json():
    """Contract: whatever the extractor returns is valid parseable JSON."""
    for raw in ['{"a":1}', '```json\n{"a":{"b":2}}\n```', '{"note":"} { "}']:
        candidate = _extract_balanced_json_object(raw)
        assert candidate is not None
        json.loads(candidate)   # must not raise
        
        
# =============================================================================
# COVERAGE-LIFT — LLM function error arms (grammar / assumption / cluster)
# Direct async unit tests: patch text_quality.AsyncAnthropic with a fake and
# toggle the API key. Exercises the no-key / truncation / malformed / non-dict /
# HTTP-error / generic-exception arms plus the happy paths.
# =============================================================================

from types import SimpleNamespace

import httpx
import pytest

import app.services.text_quality as tq
from app.services.text_quality import (
    grammar_fix_batch,
    check_assumption_violations,
    cluster_for_consistency,
)


class _FakeResp:
    def __init__(self, text="{}", stop_reason="end_turn", empty=False):
        self.content = [] if empty else [SimpleNamespace(text=text)]
        self.stop_reason = stop_reason


def _install(monkeypatch, *, text="{}", stop_reason="end_turn",
             empty=False, raise_exc=None, key="test-key"):
    """Patch text_quality.AsyncAnthropic with a fake client + set the API key."""
    monkeypatch.setattr(tq.settings, "ANTHROPIC_API_KEY", key)

    class _Messages:
        async def create(self, **kw):
            if raise_exc is not None:
                raise raise_exc
            return _FakeResp(text=text, stop_reason=stop_reason, empty=empty)

    class _Client:
        def __init__(self, *a, **k):
            self.messages = _Messages()

    monkeypatch.setattr(tq, "AsyncAnthropic", lambda *a, **k: _Client())


# ── grammar_fix_batch ─────────────────────────────────────────────────────────

async def test_grammar_empty_payload_no_client(monkeypatch):
    """All-empty fields → returns {} without ever building a client."""
    # No _install: if it tried to call the LLM it would hit the real class and fail.
    monkeypatch.setattr(tq.settings, "ANTHROPIC_API_KEY", "test-key")
    out = await grammar_fix_batch({"a": "", "b": "   "})
    assert out == {}


async def test_grammar_no_api_key(monkeypatch):
    _install(monkeypatch, key="")
    out = await grammar_fix_batch({"description": "some text"})
    assert out == {}


async def test_grammar_truncation_returns_empty(monkeypatch):
    _install(monkeypatch, text='{"description": "fixed"}', stop_reason="max_tokens")
    out = await grammar_fix_batch({"description": "text"})
    assert out == {}


async def test_grammar_malformed_json_returns_empty(monkeypatch):
    _install(monkeypatch, text="not json at all")
    out = await grammar_fix_batch({"description": "text"})
    assert out == {}


async def test_grammar_non_dict_returns_empty(monkeypatch):
    _install(monkeypatch, text="[1, 2, 3]")   # balanced but a list, not an object
    out = await grammar_fix_batch({"description": "text"})
    assert out == {}


async def test_grammar_http_error_swallowed(monkeypatch):
    _install(monkeypatch, raise_exc=httpx.HTTPError("boom"))
    out = await grammar_fix_batch({"description": "text"})
    assert out == {}


async def test_grammar_generic_exception_swallowed(monkeypatch):
    _install(monkeypatch, raise_exc=RuntimeError("unexpected"))
    out = await grammar_fix_batch({"description": "text"})
    assert out == {}


async def test_grammar_empty_content_returns_empty(monkeypatch):
    _install(monkeypatch, empty=True)
    out = await grammar_fix_batch({"description": "text"})
    assert out == {}


async def test_grammar_happy_returns_only_changed_keys(monkeypatch):
    # Returns a change for 'description' but an unchanged value for 'safe_state'.
    _install(monkeypatch, text='{"description": "Fixed text.", "safe_state": "same"}')
    out = await grammar_fix_batch({"description": "fixed text", "safe_state": "same"})
    assert out == {"description": "Fixed text."}   # unchanged safe_state dropped


# ── check_assumption_violations ─────────────────────────────────────────────────

async def test_assumption_empty_inputs_no_client(monkeypatch):
    monkeypatch.setattr(tq.settings, "ANTHROPIC_API_KEY", "test-key")
    assert await check_assumption_violations([], [{"id": "a1"}]) == {}
    assert await check_assumption_violations(["A"], []) == {}


async def test_assumption_no_api_key(monkeypatch):
    _install(monkeypatch, key="")
    out = await check_assumption_violations(["A"], [{"id": "a1"}])
    assert out == {}


async def test_assumption_truncation_returns_empty(monkeypatch):
    _install(monkeypatch, text='{"a1": {"severity": "S1"}}', stop_reason="max_tokens")
    out = await check_assumption_violations(["A"], [{"id": "a1"}])
    assert out == {}


async def test_assumption_malformed_returns_empty(monkeypatch):
    _install(monkeypatch, text="garbage")
    out = await check_assumption_violations(["A"], [{"id": "a1"}])
    assert out == {}


async def test_assumption_filters_unknown_ids(monkeypatch):
    _install(monkeypatch, text='{"a1": {"severity": "S1"}, "ghost": {"severity": "S2"}}')
    out = await check_assumption_violations(["A"], [{"id": "a1"}])
    assert set(out.keys()) == {"a1"}   # 'ghost' not in row ids → dropped


# ── cluster_for_consistency ──────────────────────────────────────────────────

async def test_cluster_empty_rows(monkeypatch):
    monkeypatch.setattr(tq.settings, "ANTHROPIC_API_KEY", "test-key")
    out = await cluster_for_consistency([])
    assert out == {"severity_clusters": [], "controllability_clusters": []}


async def test_cluster_no_api_key(monkeypatch):
    _install(monkeypatch, key="")
    out = await cluster_for_consistency([{"id": "a1"}, {"id": "a2"}])
    assert out == {"severity_clusters": [], "controllability_clusters": []}


async def test_cluster_truncation_returns_empty(monkeypatch):
    _install(monkeypatch, text='{"severity_clusters": [["a1","a2"]]}',
             stop_reason="max_tokens")
    out = await cluster_for_consistency([{"id": "a1"}, {"id": "a2"}])
    assert out == {"severity_clusters": [], "controllability_clusters": []}


async def test_cluster_malformed_returns_empty(monkeypatch):
    _install(monkeypatch, text="nope")
    out = await cluster_for_consistency([{"id": "a1"}, {"id": "a2"}])
    assert out == {"severity_clusters": [], "controllability_clusters": []}


async def test_cluster_drops_singletons_and_unknown_ids(monkeypatch):
    _install(monkeypatch, text=(
        '{"severity_clusters": [["a1","a2"], ["a3"], ["a1","ghost"]],'
        ' "controllability_clusters": []}'
    ))
    out = await cluster_for_consistency([{"id": "a1"}, {"id": "a2"}, {"id": "a3"}])
    # ["a1","a2"] kept; ["a3"] singleton dropped; ["a1","ghost"] → ["a1"] singleton dropped
    assert out["severity_clusters"] == [["a1", "a2"]]
    assert out["controllability_clusters"] == []