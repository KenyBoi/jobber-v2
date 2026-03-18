#!/usr/bin/env python3
"""
Export all completed job results from Supabase coordination_jobs table.

This script queries the coordination_jobs table and exports all completed jobs
to results/hatchet/*.json files, then creates a batch PR with all results.

Usage:
    export SUPABASE_URL=your_url
    export SUPABASE_SERVICE_ROLE_KEY=your_key
    python workflows/export_supabase_completed_jobs.py
"""

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("export_supabase")

try:
    from supabase import create_client
except ImportError:
    logger.error("supabase library not installed. Install with: pip install supabase")
    sys.exit(1)


def load_env():
    """Load Supabase credentials from .env.supabase."""
    env_file = Path(__file__).parent.parent / ".env.supabase"
    if not env_file.exists():
        logger.error(f".env.supabase not found at {env_file}")
        return None, None

    env_vars = {}
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                env_vars[key.strip()] = value.strip()

    url = env_vars.get("SUPABASE_URL")
    key = env_vars.get("SUPABASE_SERVICE_ROLE_KEY")

    if not url or not key:
        logger.error("SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not found in .env.supabase")
        return None, None

    return url, key


def connect_supabase(url: str, key: str):
    """Connect to Supabase."""
    try:
        client = create_client(url, key)
        logger.info("[OK] Connected to Supabase")
        return client
    except Exception as e:
        logger.error(f"Failed to connect to Supabase: {e}")
        return None


def fetch_completed_jobs(client) -> List[dict]:
    """Fetch all completed jobs from coordination_jobs table."""
    try:
        response = client.table("coordination_jobs").select("*").eq("status", "completed").execute()
        jobs = response.data if response.data else []
        logger.info(f"[OK] Fetched {len(jobs)} completed jobs from Supabase")
        return jobs
    except Exception as e:
        logger.error(f"Failed to fetch completed jobs: {e}")
        return []


def export_jobs_to_files(jobs: List[dict]) -> int:
    """Export completed jobs to results/hatchet/*.json files."""
    results_dir = Path(__file__).parent.parent / "results" / "hatchet"
    results_dir.mkdir(parents=True, exist_ok=True)

    exported_count = 0
    for job in jobs:
        task_id = job.get("id")
        title = job.get("title", "unknown")
        status = job.get("status", "unknown")
        output = job.get("output")
        error = job.get("error")
        completed_at = job.get("completed_at")

        # Skip if task_id is missing
        if not task_id:
            logger.warning("Job missing id field, skipping")
            continue

        # Create result file
        result = {
            "task_id": task_id,
            "title": title,
            "status": status,
            "output": output,
            "error": error,
            "completed_at": completed_at,
            "source": "supabase_coordination_jobs",
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

        result_file = results_dir / f"{task_id}.json"
        try:
            result_file.write_text(json.dumps(result, indent=2))
            exported_count += 1
            logger.info(f"[OK] Exported {task_id}: {title[:50]}")
        except Exception as e:
            logger.error(f"Failed to export {task_id}: {e}")

    return exported_count


def main():
    logger.info("=" * 70)
    logger.info("Export Completed Jobs from Supabase")
    logger.info("=" * 70)
    logger.info("")

    # Load credentials
    url, key = load_env()
    if not url or not key:
        sys.exit(1)

    # Connect to Supabase
    client = connect_supabase(url, key)
    if not client:
        sys.exit(1)

    logger.info("")

    # Fetch completed jobs
    jobs = fetch_completed_jobs(client)
    if not jobs:
        logger.info("No completed jobs found in Supabase")
        sys.exit(0)

    logger.info("")

    # Export jobs to files
    exported_count = export_jobs_to_files(jobs)

    logger.info("")
    logger.info("=" * 70)
    logger.info(f"Export complete: {exported_count} jobs exported to results/hatchet/")
    logger.info("=" * 70)
    logger.info("")
    logger.info("Next steps:")
    logger.info("1. Review exported results: results/hatchet/*.json")
    logger.info("2. Create batch PR: python workflows/sync_hatchet_results.py --batch-pr")
    logger.info("")


if __name__ == "__main__":
    main()
