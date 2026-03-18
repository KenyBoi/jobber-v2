#!/usr/bin/env python3
"""Print the canonical manual setup guide for the Hatchet A2A poller schedule."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("setup_a2a_poller")

WORKFLOW_NAME = "a2a-pool-poller"
CRON_EXPRESSION = "*/30 * * * * *"
SETUP_GUIDE = ROOT / "docs" / "HATCHET_A2A_POLLER_SETUP.md"


def _load_hatchet() -> object:
    try:
        from hatchet_sdk import Hatchet  # noqa: PLC0415
    except ImportError:
        logger.error("hatchet-sdk not installed. Install with: pip install hatchet-sdk")
        raise SystemExit(1) from None

    token = os.environ.get("HATCHET_CLIENT_TOKEN", "").strip()
    if not token:
        logger.error("HATCHET_CLIENT_TOKEN environment variable not set")
        logger.error(
            "Set it with PowerShell: $env:HATCHET_CLIENT_TOKEN='your_token_here'"
        )
        raise SystemExit(1)

    try:
        return Hatchet(api_key=token)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.error("Failed to initialize Hatchet client: %s", exc)
        raise SystemExit(1) from exc


def _log_manual_setup() -> None:
    logger.info("")
    logger.info("=" * 70)
    logger.info("MANUAL SETUP REQUIRED IN HATCHET CLOUD DASHBOARD")
    logger.info("=" * 70)
    logger.info("1. Open Hatchet Cloud Dashboard: https://hatchet.run")
    logger.info("2. Select your tenant and project")
    logger.info("3. Navigate to: Workflows -> %s", WORKFLOW_NAME)
    logger.info("4. Open the Schedule or Triggers tab")
    logger.info("5. Create a schedule with these values:")
    logger.info("   - Cron Expression: %s", CRON_EXPRESSION)
    logger.info("   - Description: Auto-poll A2A sprint pool")
    logger.info("   - Enabled: YES")
    logger.info("6. Save the schedule")
    logger.info("")
    logger.info("After setup:")
    logger.info("  - Workflow will run every 30 seconds")
    logger.info("  - Check Workflow Runs to monitor executions")
    logger.info("  - Review each run for logs and failures")
    logger.info("")
    logger.info("Optional CLI pattern when Hatchet exposes schedule management:")
    logger.info("  hatchet workflow schedule %s \\", WORKFLOW_NAME)
    logger.info("    --cron '%s' \\", CRON_EXPRESSION)
    logger.info("    --enabled")
    logger.info("=" * 70)


def main() -> int:
    logger.info("+" + "=" * 68 + "+")
    logger.info("|  A2A Poller Schedule Setup                                         |")
    logger.info("+" + "=" * 68 + "+")
    logger.info("")

    _load_hatchet()
    logger.info("Connected to Hatchet Cloud")
    logger.info("Workflow targeted for scheduling: %s", WORKFLOW_NAME)
    logger.info("Schedule guide reference: %s", SETUP_GUIDE)
    _log_manual_setup()
    logger.info("")
    logger.info("Status: awaiting manual schedule creation in Hatchet Cloud")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
