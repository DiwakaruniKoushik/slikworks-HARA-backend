# app/utils/change_tracker.py

"""
Change Tracking for Risk Assessments.

Compares old vs new field values and builds a change_log entry.
Text comparison strips whitespace and special characters to detect
whether AI rephrasing actually changed the semantic content.

Usage:
    entry = build_change_entry(existing_doc, new_changes, user, trigger)
    if entry:
        await append_change_log(collection, assessment_id, entry)

The change_log is capped at 20 entries (most recent).
"""

import re
import logging
from datetime import datetime
from typing import Optional
from bson import ObjectId

logger = logging.getLogger(__name__)

# Fields to track — flat fields on the assessment document
_TRACKED_FIELDS = {
    "hazardous_event",
    "severity",
    "severity_rationale",
    "controllability",
    "controllability_rationale",
    "asil",
    "unreasonable_risk",
    "safety_goal",
    "safety_goal_id",
    "safe_state",
    "status",
    "crash_type",
    "not_applicable",
    "not_applicable_reason",
}

# Nested fields inside the ac subdocument
_TRACKED_AC_FIELDS = {"Y", "alpha"}

_MAX_LOG_SIZE = 20


def _normalize_text(s: str) -> str:
    """
    Normalize text for comparison:
    - lowercase
    - strip leading/trailing whitespace
    - collapse internal whitespace to single space
    - remove special characters (keep only alphanumeric + spaces)
    """
    if not s:
        return ""
    text = s.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _values_differ(old_val, new_val, field: str) -> bool:
    """
    Determine if two values are meaningfully different.
    For text fields: compare normalized text.
    For everything else: direct equality check.
    """
    _TEXT_FIELDS = {
        "hazardous_event",
        "severity_rationale",
        "controllability_rationale",
        "safety_goal",
        "safe_state",
        "not_applicable_reason",
    }

    # Both None/empty → no change
    if (old_val is None or old_val == "") and (new_val is None or new_val == ""):
        return False

    if field in _TEXT_FIELDS:
        old_norm = _normalize_text(str(old_val)) if old_val else ""
        new_norm = _normalize_text(str(new_val)) if new_val else ""
        return old_norm != new_norm

    return old_val != new_val


def _get_existing_value(existing, field: str):
    """Extract a field value from the existing assessment (Pydantic model or dict)."""
    if existing is None:
        return None
    if isinstance(existing, dict):
        return existing.get(field)
    return getattr(existing, field, None)


def _truncate(val, max_len: int = 200):
    """Truncate string values for storage. Non-strings pass through."""
    if isinstance(val, str) and len(val) > max_len:
        return val[:max_len] + "…"
    return val


def build_change_entry(
    existing,
    new_changes: dict,
    user: str,
    trigger: str,
) -> Optional[dict]:
    """
    Compare existing assessment against new_changes dict.
    Returns a change_log entry dict, or None if nothing actually changed.

    Args:
        existing: RiskAssessmentInDB model or raw dict (the document before update)
        new_changes: dict of field→value being written
        user: email or "system:generate_all"
        trigger: "generate_all", "manual_edit", "ac_update", etc.
    """
    changes = []

    # Check flat tracked fields
    for field in _TRACKED_FIELDS:
        if field not in new_changes:
            continue
        old_val = _get_existing_value(existing, field)
        new_val = new_changes[field]
        if _values_differ(old_val, new_val, field):
            changes.append({
                "field": field,
                "from":  _truncate(old_val),
                "to":    _truncate(new_val),
            })

    # Check nested ac fields (Y, alpha)
    if "ac" in new_changes and new_changes["ac"] is not None:
        existing_ac = _get_existing_value(existing, "ac") or {}
        if isinstance(existing_ac, dict):
            new_ac = new_changes["ac"]
            for ac_field in _TRACKED_AC_FIELDS:
                if ac_field in new_ac:
                    old_val = existing_ac.get(ac_field)
                    new_val = new_ac[ac_field]
                    if old_val != new_val:
                        changes.append({
                            "field": f"ac.{ac_field}",
                            "from":  old_val,
                            "to":    new_val,
                        })

    if not changes:
        return None

    return {
        "id":        str(ObjectId()),
        "timestamp": datetime.utcnow(),
        "user":      user,
        "trigger":   trigger,
        "changes":   changes,
    }


async def append_change_log(
    collection,
    assessment_id: str,
    entry: dict,
) -> None:
    """
    Append a change_log entry to the assessment document.
    Uses $push with $slice to cap at _MAX_LOG_SIZE (newest kept).

    Handles the case where change_log is null (not an array) by
    initializing it to [] first — MongoDB $push fails on null fields.
    """
    try:
        # Step 1: If change_log is null, initialize to empty array.
        # MongoDB $push cannot operate on a null field — it requires
        # an array or a missing field (which it auto-creates).
        await collection.update_one(
            {"_id": ObjectId(assessment_id), "change_log": None},
            {"$set": {"change_log": []}},
        )

        # Step 2: Push the entry, prepend (newest first), cap at N.
        await collection.update_one(
            {"_id": ObjectId(assessment_id)},
            {
                "$push": {
                    "change_log": {
                        "$each":     [entry],
                        "$position": 0,          # prepend (newest first)
                        "$slice":    _MAX_LOG_SIZE,  # keep first N (newest)
                    }
                }
            },
        )
    except Exception as exc:
        logger.error(f"[CHANGE_LOG] Failed to append for {assessment_id}: {exc}")