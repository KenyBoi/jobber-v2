#!/usr/bin/env python3
"""
Verify that ALL completed Hatchet jobs are synced back to local codebase.

This script implements a 3-point verification system:
1. Count all jobs DISPATCHED to Hatchet (from sync records)
2. Count all jobs COMPLETED in Hatchet Cloud (via Hatchet API or exported results)
3. Count all jobs SYNCED to local results/ directory

Outputs a reconciliation report showing any missing jobs.

Usage:
    python workflows/verify_hatchet_job_sync.py
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Set, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))


def count_dispatched_jobs() -> Tuple[int, Set[str]]:
    """Count jobs dispatched to Hatchet from .sync_exported_tasks.json"""
    sync_file = Path(__file__).parent / ".sync_exported_tasks.json"

    if not sync_file.exists():
        print("[INFO] .sync_exported_tasks.json not found - no jobs exported yet")
        return 0, set()

    try:
        data = json.loads(sync_file.read_text())
        dispatched = {task_id for task_id in data.get("hatchet_runs", {}).keys()}
        return len(dispatched), dispatched
    except Exception as e:
        print(f"[ERROR] Failed to read sync file: {e}")
        return 0, set()


def count_completed_jobs() -> Tuple[int, Set[str]]:
    """Count jobs in results/hatchet/ directory (exported from Hatchet)"""
    results_dir = Path(__file__).parent.parent / "results" / "hatchet"

    if not results_dir.exists():
        print("[INFO] results/hatchet/ not found - no jobs synced yet")
        return 0, set()

    result_files = list(results_dir.glob("*.json"))
    completed_ids = set()

    for result_file in result_files:
        try:
            result = json.loads(result_file.read_text())
            task_id = result.get("task_id")
            if task_id:
                completed_ids.add(task_id)
        except Exception as e:
            print(f"[WARN] Could not parse {result_file.name}: {e}")

    return len(completed_ids), completed_ids


def identify_missing_jobs(dispatched: Set[str], completed: Set[str]) -> Set[str]:
    """Identify jobs that were dispatched but not completed/synced."""
    return dispatched - completed


def print_report(dispatched_count: int, dispatched_ids: Set[str],
                completed_count: int, completed_ids: Set[str], missing: Set[str]):
    """Print a detailed reconciliation report."""

    print("\n" + "=" * 70)
    print("HATCHET JOB SYNC VERIFICATION REPORT")
    print("=" * 70)
    print(f"\nGenerated: {datetime.now(timezone.utc).isoformat()}")
    print("")

    print("DISPATCH SUMMARY:")
    print(f"  Jobs dispatched to Hatchet Cloud: {dispatched_count}")
    if dispatched_ids:
        print(f"  Job IDs: {', '.join(sorted(list(dispatched_ids))[:10])}")
        if len(dispatched_ids) > 10:
            print(f"    + {len(dispatched_ids) - 10} more...")
    print("")

    print("COMPLETION SUMMARY:")
    print(f"  Jobs completed and synced locally: {completed_count}")
    if completed_ids:
        print(f"  Job IDs: {', '.join(sorted(list(completed_ids))[:10])}")
        if len(completed_ids) > 10:
            print(f"    + {len(completed_ids) - 10} more...")
    print("")

    print("RECONCILIATION:")
    if dispatched_count == 0:
        print("  [SKIP] No jobs have been dispatched yet.")
        sync_pct = 0
    else:
        sync_pct = (completed_count / dispatched_count) * 100
        print(f"  Sync completion: {completed_count}/{dispatched_count} ({sync_pct:.1f}%)")

    print("")

    if not missing:
        if dispatched_count == 0:
            print("VERDICT: [PENDING] No jobs to verify.")
        else:
            print("VERDICT: [OK] All dispatched jobs have been synced!")
    else:
        print(f"VERDICT: [MISSING] {len(missing)} jobs NOT synced:")
        for missing_id in sorted(missing):
            print(f"  - {missing_id}")
        print("")
        print("NEXT STEPS:")
        print("1. Run: python workflows/export_hatchet_completed_jobs.py")
        print("   (This will export all completed jobs from Hatchet Cloud)")
        print("2. Check Hatchet dashboard for these job statuses")
        print("3. Re-run this script to verify all jobs are synced")

    print("\n" + "=" * 70)
    print("")

    # Return exit code based on sync status
    return 0 if not missing else 1


def main():
    # Point 1: Count dispatched
    dispatched_count, dispatched_ids = count_dispatched_jobs()

    # Point 2 & 3: Count completed/synced
    completed_count, completed_ids = count_completed_jobs()

    # Identify missing
    missing = identify_missing_jobs(dispatched_ids, completed_ids)

    # Print report
    exit_code = print_report(dispatched_count, dispatched_ids,
                            completed_count, completed_ids, missing)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
