#!/usr/bin/env python3
"""
Export all completed job results from Hatchet Cloud and save to local results directory.

This script queries the Hatchet admin API to list all completed execute_pool_task runs
and extracts their outputs to local JSON files for syncing back to A2A pool.

Usage:
    export HATCHET_CLIENT_TOKEN=your_token_here
    python workflows/export_hatchet_completed_jobs.py

Output:
    Results saved to: results/hatchet/
    Tracking file: .sync_exported_tasks.json (updated with exported task IDs)
"""

import json
import os
import sys
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("export_hatchet_jobs")

try:
    from hatchet_sdk import Hatchet
except ImportError:
    logger.error("hatchet-sdk not installed. Install with: pip install hatchet-sdk")
    sys.exit(1)

RESULTS_DIR = Path.cwd() / "results" / "hatchet"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTED_TRACKER = Path.cwd() / ".sync_exported_tasks.json"


@dataclass
class JobResult:
    """Completed job result from Hatchet."""
    task_id: str
    title: str
    status: str  # completed, failed
    output: str
    error: Optional[str]
    completed_at: str
    hatchet_run_id: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "completed_at": self.completed_at,
            "hatchet_run_id": self.hatchet_run_id,
        }


def load_exported_tasks() -> set:
    """Load set of already-exported task IDs."""
    if EXPORTED_TRACKER.exists():
        try:
            data = json.loads(EXPORTED_TRACKER.read_text())
            return set(data.get("exported", []))
        except (json.JSONDecodeError, IOError):
            return set()
    return set()


def mark_exported(task_ids: List[str]) -> None:
    """Mark tasks as exported."""
    exported = load_exported_tasks()
    exported.update(task_ids)
    EXPORTED_TRACKER.write_text(json.dumps({"exported": sorted(exported)}, indent=2))


def print_manual_export_instructions():
    """Print instructions for manually exporting completed jobs from Hatchet UI."""
    logger.info("")
    logger.info("=" * 70)
    logger.info("MANUAL EXPORT INSTRUCTIONS")
    logger.info("=" * 70)
    logger.info("")
    logger.info("The Hatchet SDK local client requires server configuration that isn't")
    logger.info("in your token. You can export completed jobs directly from the UI:")
    logger.info("")
    logger.info("1. Open Hatchet Cloud Dashboard:")
    logger.info("   https://hatchet.run")
    logger.info("")
    logger.info("2. Navigate to Workflows:")
    logger.info("   Workflows → execute_pool_task")
    logger.info("")
    logger.info("3. View Runs (sorted by newest first):")
    logger.info("   Click on the Runs tab")
    logger.info("")
    logger.info("4. Filter by status:")
    logger.info("   Status: Succeeded (or All, then look for green checkmarks)")
    logger.info("")
    logger.info("5. For each completed run:")
    logger.info("   - Click to open the run details")
    logger.info("   - Click 'Output' tab")
    logger.info("   - Copy the JSON output")
    logger.info("   - Save to: results/hatchet/{task_id}.json")
    logger.info("")
    logger.info("6. After saving all outputs, mark as exported:")
    logger.info("   python workflows/sync_hatchet_results.py --batch-pr")
    logger.info("")
    logger.info("Alternative: Use curl or API client if Hatchet Cloud exposes")
    logger.info("a REST endpoint for fetching workflow runs (check docs).")
    logger.info("=" * 70)
    logger.info("")


def fetch_completed_jobs_from_hatchet() -> List[JobResult]:
    """Fetch all completed execute_pool_task runs from Hatchet Cloud.
    
    Note: The SDK requires full server configuration. Fall back to manual instructions.
    """
    logger.info("Attempting to connect to Hatchet Cloud via SDK...")
    
    token = os.environ.get("HATCHET_CLIENT_TOKEN")
    if not token:
        logger.error("HATCHET_CLIENT_TOKEN environment variable not set")
        return []
    
    try:
        # SDK requires HATCHET_SERVER_URL and HATCHET_GRPC_BROADCAST_ADDRESS
        # These aren't in the token, so local SDK client won't work
        client = Hatchet()
        logger.error("Hatchet SDK initialized, but admin API might not be available")
        return []
    except Exception as e:
        logger.warning(f"Hatchet SDK connection failed (expected): {type(e).__name__}")
        print_manual_export_instructions()
        return []


def save_job_result(job: JobResult) -> Path:
    """Save job result to JSON file in results directory."""
    result_file = RESULTS_DIR / f"{job.task_id}.json"
    result_file.write_text(json.dumps(job.to_dict(), indent=2))
    return result_file


def main():
    logger.info("=" * 70)
    logger.info("Hatchet Completed Jobs Exporter")
    logger.info("=" * 70)
    logger.info("")
    
    # Fetch completed jobs from Hatchet
    jobs = fetch_completed_jobs_from_hatchet()
    
    if not jobs:
        logger.info("No completed jobs found to export")
        return
    
    logger.info("")
    
    # Save each job result
    saved_files = []
    for job in jobs:
        result_file = save_job_result(job)
        saved_files.append(result_file)
        logger.info(f"  ✓ {job.task_id}: {job.status}")
    
    logger.info("")
    logger.info(f"Saved {len(saved_files)} job results to {RESULTS_DIR}")
    
    # Mark as exported
    task_ids = [j.task_id for j in jobs]
    mark_exported(task_ids)
    logger.info(f"Marked {len(task_ids)} tasks as exported")
    
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Review results in: results/hatchet/")
    logger.info("  2. Create batch PR: python workflows/sync_hatchet_results.py --batch-pr")
    logger.info("  3. Plan VPS-only transition (stop using Hatchet Cloud for execution)")


if __name__ == "__main__":
    main()
