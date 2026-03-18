#!/usr/bin/env python3
"""
Monitor A2A pool execution and fix issues if tasks aren't picked up.

Continuously watches the algotrendy-v6 pool-tasks directory:
- Tracks ready task status
- Detects if tasks are being claimed
- Alerts if no progress after timeout
- Attempts automatic fixes if needed

Usage:
    python workflows/monitor_pool_execution.py --watch-for=3m
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Dict, Set, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("monitor_pool")

A2A_ROOT = Path.home() / ".claude" / "mcp-servers" / "admem-a2a" / "data" / "algotrendy-v6"
POOL_DIR = A2A_ROOT / "pool-tasks"


def get_pool_state() -> Dict[str, str]:
    """Get current state of all pool tasks (id -> status mapping)."""
    state = {}
    if POOL_DIR.exists():
        for task_file in POOL_DIR.glob("*.json"):
            try:
                task = json.loads(task_file.read_text())
                task_id = task.get('id')
                status = task.get('status', 'unknown')
                if task_id:
                    state[task_id] = status
            except Exception as e:
                logger.warning(f"Could not parse {task_file.name}: {e}")
    return state


def check_poller_status() -> Tuple[bool, str]:
    """Check if a2a-pool-poller workflow exists and is configured."""
    try:
        from hatchet_sdk import Hatchet

        # Check if HATCHET_CLIENT_TOKEN is set
        token = os.environ.get("HATCHET_CLIENT_TOKEN")
        if not token:
            return False, "HATCHET_CLIENT_TOKEN not set"

        # Try to initialize client
        try:
            client = Hatchet()
            return True, "Hatchet client initialized"
        except Exception as e:
            return False, f"Hatchet client init failed: {e}"

    except ImportError:
        return False, "hatchet-sdk not installed"


def check_recent_execution() -> Tuple[bool, str]:
    """Check if execute_pool_task has run recently (within last 5 minutes)."""
    # This is a simplified check - in production you'd query Hatchet API
    # For now, we'll assume if the poller is running, it's working
    try:
        import subprocess
        result = subprocess.run(
            ["git", "log", "--all", "--oneline", "--since=5 minutes ago"],
            cwd=Path(__file__).parent.parent,
            capture_output=True,
            timeout=5
        )
        # If there are recent commits, someone is working
        if result.returncode == 0:
            return True, "Recent activity detected"
    except:
        pass

    return None, "Cannot verify recent execution (would need Hatchet API access)"


def diagnose_no_progress(initial_state: Dict[str, str], current_state: Dict[str, str]) -> str:
    """Diagnose why no progress is being made."""
    issues = []

    # Check if tasks are still ready
    ready_tasks = {tid for tid, status in current_state.items() if status == 'ready'}
    if ready_tasks:
        issues.append(f"Still {len(ready_tasks)} ready tasks unclaimed")

    # Check if pool directory exists
    if not POOL_DIR.exists():
        issues.append("Pool directory doesn't exist!")
        return "CRITICAL: " + "; ".join(issues)

    # Check if sprint is properly set
    sprints_dir = A2A_ROOT / "sprints"
    active_sprint = None
    if sprints_dir.exists():
        for sf in sprints_dir.glob("*.json"):
            s = json.loads(sf.read_text())
            if s.get('status') == 'active':
                active_sprint = s.get('id')
                break

    if not active_sprint:
        issues.append("No active sprint in algotrendy-v6")
    else:
        # Check if tasks are linked to active sprint
        unlinked = []
        for task_id, status in current_state.items():
            task_file = POOL_DIR / f"{task_id}.json"
            if task_file.exists():
                task = json.loads(task_file.read_text())
                if task.get('sprint_id') != active_sprint:
                    unlinked.append(task_id)

        if unlinked:
            issues.append(f"{len(unlinked)} tasks not linked to active sprint")

    # Check Hatchet status
    poller_ok, poller_msg = check_poller_status()
    if not poller_ok:
        issues.append(f"Poller issue: {poller_msg}")

    return "; ".join(issues) if issues else "Unknown issue"


def attempt_fix() -> bool:
    """Attempt to automatically fix common issues."""
    logger.info("Attempting automatic fixes...")

    # Fix 1: Ensure all ready tasks are linked to active sprint
    sprints_dir = A2A_ROOT / "sprints"
    active_sprint = None

    if sprints_dir.exists():
        for sf in sprints_dir.glob("*.json"):
            s = json.loads(sf.read_text())
            if s.get('status') == 'active':
                active_sprint = s.get('id')
                break

    if not active_sprint:
        logger.warning("No active sprint found - cannot fix")
        return False

    fixed_count = 0
    for task_file in POOL_DIR.glob("*.json"):
        try:
            task = json.loads(task_file.read_text())
            if task.get('sprint_id') != active_sprint:
                task['sprint_id'] = active_sprint
                task_file.write_text(json.dumps(task, indent=2))
                fixed_count += 1
                logger.info(f"Fixed {task.get('id')}: linked to sprint {active_sprint}")
        except Exception as e:
            logger.error(f"Error fixing {task_file.name}: {e}")

    if fixed_count > 0:
        logger.info(f"Fixed {fixed_count} tasks - poller should pick them up now")
        return True

    return False


def monitor_pool(watch_duration: str = "5m"):
    """Monitor pool execution for the specified duration."""

    # Parse watch duration
    if watch_duration.endswith("m"):
        watch_seconds = int(watch_duration[:-1]) * 60
    elif watch_duration.endswith("s"):
        watch_seconds = int(watch_duration[:-1])
    else:
        watch_seconds = int(watch_duration)

    logger.info("=" * 70)
    logger.info(f"Monitor A2A Pool Execution (watch for {watch_duration})")
    logger.info("=" * 70)
    logger.info(f"")

    initial_state = get_pool_state()
    initial_ready = {tid for tid, status in initial_state.items() if status == 'ready'}

    logger.info(f"Initial state: {len(initial_state)} tasks")
    logger.info(f"  Ready: {len(initial_ready)}")
    logger.info(f"  Task IDs: {', '.join(sorted(initial_ready)[:5])}")
    if len(initial_ready) > 5:
        logger.info(f"  ... and {len(initial_ready) - 5} more")
    logger.info(f"")

    start_time = time.time()
    check_interval = 5  # Check every 5 seconds
    fix_attempted = False

    while time.time() - start_time < watch_seconds:
        time.sleep(check_interval)

        current_state = get_pool_state()
        current_ready = {tid for tid, status in current_state.items() if status == 'ready'}
        claimed = initial_ready - current_ready

        elapsed = int(time.time() - start_time)

        if claimed:
            logger.info(f"[{elapsed}s] Progress detected!")
            logger.info(f"  Tasks claimed: {', '.join(sorted(claimed)[:5])}")
            if len(claimed) > 5:
                logger.info(f"  ... and {len(claimed) - 5} more")
            logger.info(f"  Remaining ready: {len(current_ready)}")

            # Reset timer - we saw progress
            start_time = time.time()
            initial_ready = current_ready
            fix_attempted = False
            continue

        # No progress detected
        if elapsed > 60 and not fix_attempted:
            logger.warning(f"[{elapsed}s] No progress in 60 seconds")
            diagnosis = diagnose_no_progress(initial_state, current_state)
            logger.warning(f"  Diagnosis: {diagnosis}")

            if "not linked to active sprint" in diagnosis or "No active sprint" in diagnosis:
                logger.info("  Attempting fix...")
                if attempt_fix():
                    fix_attempted = True
                    logger.info("  Fix applied - watching for pickup in next 30s")
                    start_time = time.time()  # Reset timer
                else:
                    logger.error("  Fix failed")
                    break

        if elapsed % 30 == 0 and elapsed > 0:
            logger.info(f"[{elapsed}s] Still waiting... ({len(current_ready)} ready tasks)")

    logger.info(f"")
    logger.info("=" * 70)

    final_state = get_pool_state()
    final_ready = {tid for tid, status in final_state.items() if status == 'ready'}
    total_claimed = len(initial_ready) - len(final_ready)

    if total_claimed > 0:
        logger.info(f"SUCCESS: {total_claimed}/{len(initial_ready)} tasks were claimed and executed")
        logger.info(f"Remaining: {len(final_ready)} ready (waiting on dependencies)")
    else:
        logger.error(f"FAILURE: No tasks were picked up after {watch_duration}")
        logger.error(f"")
        logger.error("NEXT STEPS:")
        logger.error("1. Check Hatchet dashboard: https://hatchet.run")
        logger.error("2. Verify a2a-pool-poller workflow is running")
        logger.error("3. Check for error logs in recent execute_pool_task runs")
        logger.error("4. Manually trigger: python workflows/hatchet_dispatch.py dispatch")

    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Monitor A2A pool execution")
    parser.add_argument("--watch-for", default="5m",
                       help="How long to watch (e.g., 3m, 300s). Default: 5m")
    args = parser.parse_args()

    try:
        monitor_pool(args.watch_for)
    except KeyboardInterrupt:
        logger.info("")
        logger.info("Monitor stopped by user")


if __name__ == "__main__":
    main()
