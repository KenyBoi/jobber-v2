#!/usr/bin/env python3
"""
Trigger the Hatchet-powered /collect workflow.

Usage:
    python workflows/collect_dispatch.py --tier S,A
    python workflows/collect_dispatch.py --limit 20
    python workflows/collect_dispatch.py --tier S --via-hatchet
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def _load_env_file_into_process(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        cleaned_value = value.strip().strip('"').strip("'")
        # Prefer repo-local Hatchet credentials over inherited shell state.
        if key.startswith("HATCHET_") or key not in os.environ:
            os.environ[key] = cleaned_value


def _hydrate_hatchet_env() -> None:
    configured = os.environ.get("HATCHET_ENV_FILE", "").strip()
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.exists():
            _load_env_file_into_process(configured_path)
            return
    candidates: list[Path] = []
    repo_env = Path(__file__).resolve().parents[1] / ".env.hatchet"
    cwd_env = Path.cwd() / ".env.hatchet"
    for candidate in (repo_env, cwd_env):
        if candidate not in candidates:
            candidates.append(candidate)
    for candidate in candidates:
        _load_env_file_into_process(candidate)


_hydrate_hatchet_env()

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("collect_dispatch")

try:
    from hatchet_sdk import Hatchet
except ImportError:
    logger.error("Hatchet SDK not installed. Run: pip install hatchet-sdk")
    sys.exit(1)


def dispatch_collect_workflow(
    tier: str = "all",
    limit: int = None,
    sprint_name: str = None,
) -> dict:
    """
    Dispatch the collect workflow to Hatchet Cloud.

    Args:
        tier: Filter by S/A/B/C or "all"
        limit: Max jobs to process
        sprint_name: Optional custom sprint name

    Returns:
        dict with workflow_id and status
    """
    client = Hatchet()

    logger.info(f"Dispatching /collect workflow to Hatchet Cloud")
    logger.info(f"  Tier: {tier}")
    if limit:
        logger.info(f"  Limit: {limit}")

    # SDK v1: hatchet.runs.create() (not client.admin.run_workflow)
    run_details = client.runs.create(
        workflow_name="collect_todos",
        input={
            "tier": tier,
            "limit": limit,
            "via_hatchet": True,
            "sprint_name": sprint_name,
        },
        additional_metadata={"source": "collect-dispatch-cli"},
    )

    run_id = run_details.run.metadata.id
    logger.info(f"Workflow dispatched: {run_id}")
    logger.info(f"Monitor at: https://cloud.hatchet.run/")

    return {
        "status": "dispatched",
        "workflow_id": run_id,
        "tier": tier,
        "limit": limit,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Dispatch /collect workflow to Hatchet Cloud"
    )
    parser.add_argument(
        "--tier",
        default="all",
        help="Filter by tier: S, A, B, C, or all (default: all)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max jobs to process (default: unlimited)"
    )
    parser.add_argument(
        "--sprint",
        default=None,
        help="Custom sprint name (default: auto-generate)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output instead of human-readable text",
    )

    args = parser.parse_args()

    result = dispatch_collect_workflow(
        tier=args.tier,
        limit=args.limit,
        sprint_name=args.sprint,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "workflow_id": result["workflow_id"],
                    "tier": result["tier"],
                    "limit": result["limit"],
                    "next_step": "python tools/poolpu.py all",
                }
            )
        )
        return

    print(f"\n✓ Collection workflow dispatched")
    print(f"  ID: {result['workflow_id']}")
    print(f"  Status: {result['status']}")
    print(f"\nNext step: python tools/poolpu.py all")


if __name__ == "__main__":
    main()
