#!/usr/bin/env python3
"""
SLIKWORKS — Statistics Ingestion Script
Ingests vmt_statistics and crash_statistics into MongoDB for the HARA backend.

Usage:
    python ingest_statistics.py --uri "mongodb+srv://..." --db fmea_db
    python ingest_statistics.py  # uses MONGODB_URI env var, defaults to fmea_db

Run annually when new FHWA / NHTSA CRSS files are published.
Upserts are idempotent — safe to re-run without duplicating data.
"""

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from pymongo import MongoClient, ASCENDING
    from pymongo.errors import BulkWriteError
except ImportError:
    print("ERROR: pymongo not installed. Run: pip install pymongo")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_DB_NAME = "fmea_db"
JSON_PATH = Path(__file__).parent / "slikworks_usa_statistics.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_client(uri: str) -> MongoClient:
    client = MongoClient(uri, serverSelectionTimeoutMS=10_000)
    # Trigger connection check early
    client.admin.command("ping")
    return client


def ensure_indexes(db) -> None:
    """Create compound unique indexes so upserts work cleanly."""
    db.vmt_statistics.create_index(
        [("region", ASCENDING), ("vehicle_type", ASCENDING)],
        unique=True,
        name="region_vehicle_type_unique",
    )
    db.crash_statistics.create_index(
        [("region", ASCENDING), ("vehicle_type", ASCENDING), ("hazard_category", ASCENDING)],
        unique=True,
        name="region_vehicle_hazard_unique",
    )
    # Support fast lookups by vehicle_type alone (used by /statistics/baseline)
    db.crash_statistics.create_index(
        [("vehicle_type", ASCENDING), ("hazard_category", ASCENDING)],
        name="vehicle_hazard_lookup",
    )
    print("  ✅ Indexes ensured")


def upsert_collection(collection, documents: list, key_fields: list) -> dict:
    """
    Upsert a list of documents using the given key fields as the match filter.
    Returns a summary dict with inserted / modified counts.
    """
    inserted = 0
    modified = 0

    for doc in documents:
        filter_doc = {k: doc[k] for k in key_fields}
        result = collection.replace_one(filter_doc, doc, upsert=True)
        if result.upserted_id is not None:
            inserted += 1
        elif result.modified_count > 0:
            modified += 1

    return {"inserted": inserted, "modified": modified, "unchanged": len(documents) - inserted - modified}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest SLIKWORKS statistics into MongoDB")
    parser.add_argument("--uri", default=os.getenv("MONGODB_URI"), help="MongoDB connection URI")
    parser.add_argument("--db", default=DEFAULT_DB_NAME, help=f"Database name (default: {DEFAULT_DB_NAME})")
    parser.add_argument("--json", default=str(JSON_PATH), help="Path to slikworks_usa_statistics.json")
    parser.add_argument("--dry-run", action="store_true", help="Parse and validate JSON only — no DB writes")
    args = parser.parse_args()

    # --- Load JSON ---
    json_file = Path(args.json)
    if not json_file.exists():
        print(f"ERROR: JSON file not found: {json_file}")
        sys.exit(1)

    with open(json_file) as f:
        data = json.load(f)

    vmt_docs = data.get("vmt_statistics", [])
    crash_docs = data.get("crash_statistics", [])

    print(f"Loaded: {len(vmt_docs)} vmt_statistics documents, {len(crash_docs)} crash_statistics documents")

    # --- Validate document counts ---
    assert len(vmt_docs) == 4, f"Expected 4 VMT docs, got {len(vmt_docs)}"
    assert len(crash_docs) == 36, f"Expected 36 crash docs, got {len(crash_docs)}"

    # --- Validate required fields ---
    for doc in vmt_docs:
        for field in ["region", "vehicle_type", "m_miles", "m_km", "data_year"]:
            assert field in doc, f"VMT doc missing field: {field}"

    for doc in crash_docs:
        for field in ["region", "vehicle_type", "hazard_category", "counts", "b_km", "confidence"]:
            assert field in doc, f"Crash doc missing field: {field}"
        assert "total" in doc["counts"], f"Crash doc counts missing 'total'"

    print("  ✅ Validation passed")

    if args.dry_run:
        print("\nDRY RUN — no database writes performed.")

        print("\n--- VMT Statistics ---")
        for d in vmt_docs:
            print(f"  {d['vehicle_type']}: M = {d['m_km']:,} km  (year {d['data_year']})")

        print("\n--- Crash Statistics (passenger_car sample) ---")
        for d in crash_docs:
            if d["vehicle_type"] == "passenger_car":
                b = f"{d['b_km']:,}" if d["b_km"] else "N/A"
                print(f"  {d['hazard_category']:25s}  A={d['counts']['total']:>10,}  B={b} km  conf={d['confidence']}")

        return

    # --- Connect ---
    if not args.uri:
        print("ERROR: No MongoDB URI provided. Set MONGODB_URI env var or pass --uri")
        sys.exit(1)

    print(f"\nConnecting to MongoDB (db: {args.db})...")
    try:
        client = get_client(args.uri)
        print("  ✅ Connected")
    except Exception as e:
        print(f"  ❌ Connection failed: {e}")
        sys.exit(1)

    db = client[args.db]

    # --- Ensure indexes ---
    print("Ensuring indexes...")
    ensure_indexes(db)

    # --- Upsert VMT ---
    print(f"Upserting {len(vmt_docs)} vmt_statistics documents...")
    vmt_result = upsert_collection(
        db.vmt_statistics,
        vmt_docs,
        key_fields=["region", "vehicle_type"],
    )
    print(f"  ✅ inserted={vmt_result['inserted']}  modified={vmt_result['modified']}  unchanged={vmt_result['unchanged']}")

    # --- Upsert crash ---
    print(f"Upserting {len(crash_docs)} crash_statistics documents...")
    crash_result = upsert_collection(
        db.crash_statistics,
        crash_docs,
        key_fields=["region", "vehicle_type", "hazard_category"],
    )
    print(f"  ✅ inserted={crash_result['inserted']}  modified={crash_result['modified']}  unchanged={crash_result['unchanged']}")

    # --- Verify ---
    print("\nVerifying counts in database...")
    vmt_count = db.vmt_statistics.count_documents({})
    crash_count = db.crash_statistics.count_documents({})
    print(f"  vmt_statistics:   {vmt_count} documents")
    print(f"  crash_statistics: {crash_count} documents")

    if vmt_count >= 4 and crash_count >= 36:
        print("\n✅ Ingestion complete — data is ready for the HARA backend.")
    else:
        print("\n⚠️  Unexpected document counts — please verify manually.")

    client.close()


if __name__ == "__main__":
    main()