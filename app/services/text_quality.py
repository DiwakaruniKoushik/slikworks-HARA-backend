"""
Text-quality helpers for HARA Stage 2 verification.

Three independent, idempotent passes:
    1. expand_abbreviations_in_text — first-use expansion using a curated
       automotive / functional-safety dictionary.
    2. convert_imperial_to_metric — regex-based unit conversion (mph, ft, °F, lb, …).
    3. grammar_fix_batch — batched LLM call returning corrected text per field.

All passes return the modified text (or original if no change) plus a count of
changes. Designed to be called in sequence from VerificationService.run_stage_2.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Tuple

import httpx
from anthropic import AsyncAnthropic

from app.config import settings

logger = logging.getLogger(__name__)


# =============================================================================
# Curated automotive / ISO 26262 abbreviation dictionary
# Format:  "ABBREV" -> "Full Expansion"
# Used in expansion as: "Full Expansion (ABBREV)" on first occurrence.
# =============================================================================

AUTOMOTIVE_ABBREVIATIONS: Dict[str, str] = {
    # Functional safety / standards
    "HARA":    "Hazard Analysis and Risk Assessment",
    "HAZOP":   "Hazard and Operability Study",
    "STPA":    "Systems-Theoretic Process Analysis",
    "FMEA":    "Failure Mode and Effects Analysis",
    "FMEDA":   "Failure Mode, Effects and Diagnostic Analysis",
    "FTA":     "Fault Tree Analysis",
    "ASIL":    "Automotive Safety Integrity Level",
    "QM":      "Quality Management",
    "SOTIF":   "Safety of the Intended Functionality",
    "ODD":     "Operational Design Domain",
    "FTTI":    "Fault Tolerant Time Interval",
    "FHTI":    "Fault Handling Time Interval",
    "SPI":     "Single Point Initial",
    "MPI":     "Multiple Point Initial",
    "AoU":     "Assumption of Use",

    # Active safety / ADAS
    "ABS":     "Anti-lock Braking System",
    "ESC":     "Electronic Stability Control",
    "ESP":     "Electronic Stability Program",
    "TCS":     "Traction Control System",
    "EBD":     "Electronic Brakeforce Distribution",
    "AEB":     "Autonomous Emergency Braking",
    "AEBS":    "Advanced Emergency Braking System",
    "FCW":     "Forward Collision Warning",
    "LDW":     "Lane Departure Warning",
    "LKA":     "Lane Keeping Assist",
    "LCA":     "Lane Change Assist",
    "BSD":     "Blind Spot Detection",
    "BSM":     "Blind Spot Monitoring",
    "ACC":     "Adaptive Cruise Control",
    "APA":     "Automatic Parking Assist",
    "DMS":     "Driver Monitoring System",
    "TSR":     "Traffic Sign Recognition",
    "HBA":     "High Beam Assist",
    "RCTA":    "Rear Cross Traffic Alert",
    "TPMS":    "Tire Pressure Monitoring System",
    "ADAS":    "Advanced Driver Assistance Systems",
    "AD":      "Automated Driving",

    # Powertrain / brakes / chassis
    "EPB":     "Electronic Parking Brake",
    "EPS":     "Electric Power Steering",
    "ABS/ESC": "Anti-lock Braking System / Electronic Stability Control",
    "BBW":     "Brake-by-Wire",
    "SBW":     "Steer-by-Wire",
    "DBW":     "Drive-by-Wire",
    "EV":      "Electric Vehicle",
    "HEV":     "Hybrid Electric Vehicle",
    "BEV":     "Battery Electric Vehicle",
    "ICE":     "Internal Combustion Engine",

    # Electronics / communication
    "ECU":     "Electronic Control Unit",
    "MCU":     "Microcontroller Unit",
    "SoC":     "System on Chip",
    "CAN":     "Controller Area Network",
    "LIN":     "Local Interconnect Network",
    "FlexRay": "FlexRay Communication Bus",
    "OBD":     "On-Board Diagnostics",
    "DTC":     "Diagnostic Trouble Code",
    "HMI":     "Human-Machine Interface",
    "GNSS":    "Global Navigation Satellite System",
    "GPS":     "Global Positioning System",
    "IMU":     "Inertial Measurement Unit",
    "V2X":     "Vehicle-to-Everything Communication",
    "V2V":     "Vehicle-to-Vehicle Communication",
    "V2I":     "Vehicle-to-Infrastructure Communication",

    # Industry / regulatory
    "OEM":     "Original Equipment Manufacturer",
    "NCAP":    "New Car Assessment Programme",
    "UNECE":   "United Nations Economic Commission for Europe",
    "ISO":     "International Organization for Standardization",
    "SAE":     "Society of Automotive Engineers",
    "NHTSA":   "National Highway Traffic Safety Administration",
}


# Word-boundary regex per abbreviation, case-sensitive (most abbreviations are
# uppercase / mixed case and we don't want to match common words by accident).
_ABBR_REGEXES: Dict[str, re.Pattern] = {
    abbr: re.compile(rf"(?<![A-Za-z0-9]){re.escape(abbr)}(?![A-Za-z0-9])")
    for abbr in AUTOMOTIVE_ABBREVIATIONS
}


def expand_abbreviations_in_text(
    text: str | None,
    already_expanded: set[str],
) -> Tuple[str, List[str]]:
    """
    Find each known abbreviation in `text` and expand its FIRST occurrence
    (that hasn't been expanded yet, per `already_expanded`) to
    "<Full Expansion> (<ABBR>)".

    `already_expanded` is mutated — pass the same set across multiple calls
    to enforce "expanded once per scope".

    Returns (new_text, list_of_abbrs_just_expanded).
    """
    if not text:
        return text or "", []

    new_text = text
    expanded_this_call: List[str] = []

    for abbr, expansion in AUTOMOTIVE_ABBREVIATIONS.items():
        if abbr in already_expanded:
            continue
        pattern = _ABBR_REGEXES[abbr]
        if not pattern.search(new_text):
            continue
        # Skip if the expansion is already present (avoid double-expansion)
        if expansion.lower() in new_text.lower():
            already_expanded.add(abbr)
            continue
        new_text = pattern.sub(f"{expansion} ({abbr})", new_text, count=1)
        already_expanded.add(abbr)
        expanded_this_call.append(abbr)

    return new_text, expanded_this_call


# =============================================================================
# Imperial → metric unit conversion
# =============================================================================

# Each rule: pattern, value-group index, converter, formatter.
# Patterns are case-insensitive and match the value + unit.
_UNIT_RULES = [
    # mph → km/h
    (
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:mph|miles?\s*per\s*hour)\b", re.IGNORECASE),
        lambda v: v * 1.609344,
        "km/h",
    ),
    # miles → km
    (
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:mi|miles?)\b(?!\s*per)", re.IGNORECASE),
        lambda v: v * 1.609344,
        "km",
    ),
    # feet → m
    (
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:ft|feet|foot)\b", re.IGNORECASE),
        lambda v: v * 0.3048,
        "m",
    ),
    # inches → cm
    (
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:in|inch|inches)\b(?!\s*the\b)", re.IGNORECASE),
        lambda v: v * 2.54,
        "cm",
    ),
    # pounds → kg
    (
        re.compile(r"(\d+(?:\.\d+)?)\s*(?:lbs?|pounds?)\b", re.IGNORECASE),
        lambda v: v * 0.453592,
        "kg",
    ),
    # psi → bar
    (
        re.compile(r"(\d+(?:\.\d+)?)\s*psi\b", re.IGNORECASE),
        lambda v: v * 0.0689476,
        "bar",
    ),
    # °F → °C
    (
        re.compile(r"(-?\d+(?:\.\d+)?)\s*°\s*F\b", re.IGNORECASE),
        lambda v: (v - 32) * 5 / 9,
        "°C",
    ),
]


def _fmt_value(v: float) -> str:
    """Format converted value: drop trailing .0, otherwise 1 decimal."""
    rounded = round(v, 1)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.1f}"


def convert_imperial_to_metric(text: str | None) -> Tuple[str, int]:
    """
    Replace imperial units with metric equivalents.
    Returns (new_text, count_of_replacements).
    Idempotent — running twice on the same text is a no-op.
    """
    if not text:
        return text or "", 0

    new_text = text
    count = 0
    for pattern, converter, unit in _UNIT_RULES:
        def repl(match: re.Match) -> str:
            nonlocal count
            value = float(match.group(1))
            converted = converter(value)
            count += 1
            return f"{_fmt_value(converted)} {unit}"
        new_text = pattern.sub(repl, new_text)
    return new_text, count


# =============================================================================
# Robust JSON extractor — survives chain-of-thought leak and prose tails
# =============================================================================

def _extract_balanced_json_object(raw: str) -> str | None:
    """
    Find and return the FIRST top-level balanced { ... } JSON object in `raw`.
    Returns None if no balanced object is found.

    Handles three failure modes:
    - Markdown fences (```json ... ```)
    - Chain-of-thought leak ({...valid json...} Wait, that field is...)
    - Mid-stream truncation (returns None if braces never balance)
    """
    # Strip markdown fences if present
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    # Find first opening brace
    start = text.find("{")
    if start == -1:
        return None

    # Walk forward, counting braces, while tracking string state to avoid
    # counting braces that appear inside string literals.
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start: i + 1]
    return None  # never balanced — truncation


# =============================================================================
# Grammar fix via Claude
# =============================================================================

_GRAMMAR_SYSTEM_PROMPT = """You are a professional editor specialising in
technical / functional-safety documentation. You fix grammar, spelling, and
punctuation issues WITHOUT changing the technical meaning, terminology,
numbers, units, or named entities.

Rules:
- Preserve every technical term, abbreviation, expansion, identifier, and number exactly.
- Do not rephrase sentences that are already grammatically correct.
- Do not "improve" style or shorten sentences. Only fix errors.
- If a field needs no changes, OMIT it from the output entirely.
- Return ONLY a JSON object — no markdown, no explanation.

OUTPUT FORMAT — STRICT:
Your entire response must be a single JSON object and nothing else. After
emitting the closing brace `}`, STOP IMMEDIATELY. Do not add commentary,
re-examination, "wait" statements, or any text whatsoever after the closing
brace. If every field is already correct, output exactly `{}` and stop.

The user will provide a JSON object mapping field-key → text. Return a JSON
object mapping field-key → corrected text, including ONLY the keys you
actually changed."""


async def grammar_fix_batch(
    fields: Dict[str, str],
    *,
    max_tokens: int = 16384,
) -> Dict[str, str]:
    """
    Send `fields` (key → text) to Claude. Returns dict of only the keys
    whose text was modified. Empty dict if no API key configured or
    LLM returned no edits.

    Robust to three common LLM failure modes:
    - Markdown fences around the JSON
    - Chain-of-thought leak (prose after the closing brace)
    - max_tokens truncation (logged distinctly)
    """
    # Drop empty fields — nothing to grammar-check
    payload = {k: v for k, v in fields.items() if v and v.strip()}
    if not payload:
        return {}

    if not settings.ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY not set — skipping grammar pass")
        return {}

    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    try:
        response = await client.messages.create(
            model=settings.LLM_MODEL,
            max_tokens=max_tokens,
            temperature=0,
            system=_GRAMMAR_SYSTEM_PROMPT,
            messages=[
                {
                    "role":    "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
        )
    except httpx.HTTPError as exc:
        logger.error("Grammar LLM HTTP error: %s", exc)
        return {}
    except Exception as exc:
        logger.error("Grammar LLM call failed: %s", exc)
        return {}

    if not response.content:
        return {}

    # Distinguish truncation from other failure modes for better diagnostics
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "max_tokens":
        logger.warning(
            "Grammar LLM truncated at max_tokens=%d for fields=%s — raise budget or split payload",
            max_tokens, list(payload.keys()),
        )
        return {}

    raw = response.content[0].text.strip()

    # Extract the first balanced JSON object — survives prose tails / CoT leak
    candidate = _extract_balanced_json_object(raw)
    if candidate is None:
        logger.warning("Grammar LLM produced no balanced JSON: %s", raw[:200])
        return {}

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        logger.warning("Grammar LLM JSON candidate failed to parse: %s", candidate[:200])
        return {}

    if not isinstance(parsed, dict):
        return {}

    # Only return keys that the caller actually asked about AND that changed
    result: Dict[str, str] = {}
    for key, val in parsed.items():
        if key not in payload or not isinstance(val, str):
            continue
        if val.strip() == payload[key].strip():
            continue
        result[key] = val
    return result


# =============================================================================
# Assumption-violation check (Stage 3)
# =============================================================================

_ASSUMPTION_SYSTEM_PROMPT = """You are an ISO 26262 functional-safety reviewer.
You are given a list of project ASSUMPTIONS that must be treated as hard
constraints, and a batch of risk-assessment rows. Your job: find rows that
do NOT conform to the assumptions and propose corrections that bring them
into conformance.

Treat every assumption as a hard rule from the user:
- Apply it in BOTH directions: raise scores up or drop them down, whichever
  is needed for the row to match the assumption.
- If the assumption directly states a target score (e.g. "all severity is S2",
  "controllability must be C1"), set every applicable row to that value
  unless the row is not_applicable or the assumption clearly excludes it.
- If the assumption is a physical / contextual constraint (e.g. "max speed
  60 km/h", "driver is always alert", "highway only"), re-derive the score
  from that constraint and rewrite the rationale to cite the assumption.
- If a row's scenario is fundamentally incompatible with an assumption
  (e.g. an "off-highway" scenario when an assumption says "highway only"),
  mark the row as not_applicable with a reason that cites the assumption.
- Whenever you change a score, also update the matching rationale so it
  reflects the assumption — don't leave a mismatched rationale.

Output: a single JSON object. Keys = assessment IDs that need changes.
Value for each key is an object containing ONLY the fields that should be
updated. Allowed fields:
    severity                  (S0|S1|S2|S3)
    severity_rationale        (string — must reference the assumption)
    controllability           (C0|C1|C2|C3)
    controllability_rationale (string — must reference the assumption)
    hazardous_event           (string)
    not_applicable            (true — mark only when incompatible)
    not_applicable_reason     (string — must cite the assumption)
    violation_summary         (string — one sentence: which assumption was violated and how)

Rules:
- ALWAYS include violation_summary when emitting changes for a row.
- OMIT rows entirely when every assumption is already satisfied.
- Do not invent new fields. Do not return ASIL — it is recomputed server-side.
- Return ONLY a JSON object. No markdown, no prose."""


async def check_assumption_violations(
    assumptions: List[str],
    rows:        List[Dict[str, object]],
    *,
    max_tokens:  int = 16384,
) -> Dict[str, Dict[str, object]]:
    """
    Send a batch of assessment rows and the project assumptions to Claude.
    Returns a dict { assessment_id: { field: new_value, ... } } containing
    ONLY the rows that have violations.

    `rows` should be a list of dicts each with at minimum:
        id, hazard_id, hazard_name, hazard_description,
        scenario_id, scenario_description, exposure, exposure_rationale,
        hazardous_event, severity, severity_rationale,
        controllability, controllability_rationale,
        safety_goal, safe_state
    """
    if not assumptions or not rows:
        return {}

    if not settings.ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY not set — skipping assumption check")
        return {}

    user_payload = {
        "assumptions": assumptions,
        "assessments": rows,
    }

    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    try:
        response = await client.messages.create(
            model=settings.LLM_MODEL,
            max_tokens=max_tokens,
            temperature=0,
            system=_ASSUMPTION_SYSTEM_PROMPT,
            messages=[{
                "role":    "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            }],
        )
    except httpx.HTTPError as exc:
        logger.error("Assumption LLM HTTP error: %s", exc)
        return {}
    except Exception as exc:
        logger.error("Assumption LLM call failed: %s", exc)
        return {}

    if not response.content:
        return {}

    if getattr(response, "stop_reason", None) == "max_tokens":
        logger.warning("Assumption LLM truncated at max_tokens=%d", max_tokens)
        return {}

    raw = response.content[0].text.strip()

    # Use the same robust extractor — survives prose tails
    candidate = _extract_balanced_json_object(raw)
    if candidate is None:
        logger.warning("Assumption LLM produced no balanced JSON: %s", raw[:200])
        return {}

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        logger.warning("Assumption LLM JSON candidate failed to parse: %s", candidate[:200])
        return {}

    if not isinstance(parsed, dict):
        return {}

    # Sanity-filter: only keep ids the caller asked about, with dict values
    valid_ids = {str(r.get("id")) for r in rows}
    out: Dict[str, Dict[str, object]] = {}
    for aid, patch in parsed.items():
        if aid not in valid_ids or not isinstance(patch, dict):
            continue
        out[aid] = patch
    return out


# =============================================================================
# Score-consistency clustering (Stage 4)
# =============================================================================

_CONSISTENCY_SYSTEM_PROMPT = """You are an ISO 26262 functional-safety reviewer.
You are given every applicable risk-assessment row in a HARA study. Your job
is to GROUP rows that should be scored consistently, using two different
clustering criteria — one for severity, one for controllability.

SEVERITY clustering criterion:
  Group rows whose HAZARDOUS EVENT describes substantially similar physical
  outcomes (same collision type, same energy regime, same injury mechanism,
  same target — pedestrian, vehicle, infrastructure). Two rows in the same
  cluster should have effectively the same worst-case injury outcome.

CONTROLLABILITY clustering criterion:
  Group rows whose OPERATING SCENARIO describes substantially similar
  driving / participant context (driver attentiveness, speed regime, road
  type, traffic density, visibility). Two rows in the same cluster should
  give the driver / traffic participants effectively the same reaction
  window and avoidance options.

Rules:
- A row may belong to one severity cluster AND one controllability cluster
  (clusters are independent).
- A row may belong to at most ONE cluster within each clustering.
- It is OK — and expected — for many rows to be singleton clusters (no
  similar peer). Omit singleton clusters entirely from the output.
- Clusters can cross hazards. The hazard label is just context; what matters
  is the physical similarity of the hazardous event / scenario.
- Do not invent ids. Only use ids present in the input.

Output: a single JSON object with exactly two keys:
{
  "severity_clusters":        [ ["<id>", "<id>", ...], ... ],
  "controllability_clusters": [ ["<id>", "<id>", ...], ... ]
}
Return ONLY the JSON object. No markdown, no commentary."""


async def cluster_for_consistency(
    rows:       List[Dict[str, object]],
    *,
    max_tokens: int = 16384,
) -> Dict[str, List[List[str]]]:
    """
    Send a lean view of every applicable row in the study to Claude and ask
    for two clusterings (one for severity, one for controllability).

    Returns:
        {
          "severity_clusters":        [[id, id, ...], ...],
          "controllability_clusters": [[id, id, ...], ...],
        }
    Singleton clusters are dropped. Unknown ids are filtered.
    """
    empty = {"severity_clusters": [], "controllability_clusters": []}
    if not rows:
        return empty

    if not settings.ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY not set — skipping consistency clustering")
        return empty

    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    try:
        response = await client.messages.create(
            model=settings.LLM_MODEL,
            max_tokens=max_tokens,
            temperature=0,
            system=_CONSISTENCY_SYSTEM_PROMPT,
            messages=[{
                "role":    "user",
                "content": json.dumps({"assessments": rows}, ensure_ascii=False),
            }],
        )
    except httpx.HTTPError as exc:
        logger.error("Consistency LLM HTTP error: %s", exc)
        return empty
    except Exception as exc:
        logger.error("Consistency LLM call failed: %s", exc)
        return empty

    if not response.content:
        return empty

    if getattr(response, "stop_reason", None) == "max_tokens":
        logger.warning("Consistency LLM truncated at max_tokens=%d", max_tokens)
        return empty

    raw = response.content[0].text.strip()

    candidate = _extract_balanced_json_object(raw)
    if candidate is None:
        logger.warning("Consistency LLM produced no balanced JSON: %s", raw[:200])
        return empty

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        logger.warning("Consistency LLM JSON candidate failed to parse: %s", candidate[:200])
        return empty

    if not isinstance(parsed, dict):
        return empty

    valid_ids = {str(r.get("id")) for r in rows}

    def _clean(key: str) -> List[List[str]]:
        clusters = parsed.get(key)
        if not isinstance(clusters, list):
            return []
        cleaned: List[List[str]] = []
        for cluster in clusters:
            if not isinstance(cluster, list):
                continue
            ids = [str(x) for x in cluster if str(x) in valid_ids]
            if len(ids) >= 2:
                cleaned.append(ids)
        return cleaned

    return {
        "severity_clusters":        _clean("severity_clusters"),
        "controllability_clusters": _clean("controllability_clusters"),
    }