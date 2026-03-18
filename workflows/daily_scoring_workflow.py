"""Daily Scoring Workflow

Temporal workflow scheduled daily at 2:00 AM to score all 5 hubs and check for degradations.

This workflow:
1. Scores all 5 hubs (Data, AI, Broker, ML, Health)
2. Publishes metrics to VictoriaMetrics
3. Checks for degradations against 7-day baseline
4. Pings healthchecks.io on success

Architecture:
- Uses existing FastAPI /score endpoints from unified_backend service
- Publishes metrics via VictoriaMetrics push gateway
- Uses baseline_comparator for degradation detection
- Scheduled via Temporal cron: "0 2 * * *" (daily at 2:00 AM UTC)
"""

from datetime import timedelta
from typing import Dict, Any, List
import logging

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError

with workflow.unsafe.imports_passed_through():
    from workflows.activities.scoring_activities import (
        score_all_hubs,
        publish_to_victoriametrics,
        check_for_degradations,
        ping_healthchecks,
    )

logger = logging.getLogger(__name__)


# Retry policy for scoring activities (transient network errors)
SCORING_RETRY_POLICY = RetryPolicy(
    initial_interval=timedelta(seconds=5),
    maximum_interval=timedelta(seconds=60),
    backoff_coefficient=2.0,
    maximum_attempts=3,
)


@workflow.defn
class DailyScoringWorkflow:
    """
    Daily health scoring workflow for all strategy hubs.

    Execution Flow:
    1. Score all 5 hubs (Data, AI, Broker, ML, Health)
    2. Publish metrics to VictoriaMetrics
    3. Check for degradations (current vs 7-day baseline)
    4. Ping healthchecks.io on success

    Scheduled: Daily at 2:00 AM UTC via Temporal cron
    Duration: ~10 seconds (5 parallel hub scores + 3 sequential post-processing steps)
    """

    @workflow.run
    async def run(self) -> Dict[str, Any]:
        """
        Execute daily scoring workflow.

        Returns:
            Dict with keys:
            - timestamp: Workflow execution timestamp (ISO 8601)
            - scores: Dict mapping hub_name -> overall_score
            - alerts_triggered: Count of degradation alerts
            - status: "success" | "partial_failure" | "failure"
            - errors: List of error messages (if any)
        """
        workflow.logger.info("Starting daily scoring workflow")

        errors = []

        # Step 1: Score all 5 hubs
        try:
            scores = await workflow.execute_activity(
                score_all_hubs,
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=SCORING_RETRY_POLICY,
            )
            workflow.logger.info(f"Scored {len(scores)} hubs")
        except ActivityError as e:
            workflow.logger.error(f"Hub scoring failed: {e}")
            errors.append(f"Hub scoring failed: {str(e)}")
            # Continue with empty scores to allow partial success
            scores = {}

        # Step 2: Publish to VictoriaMetrics
        if scores:
            try:
                await workflow.execute_activity(
                    publish_to_victoriametrics,
                    args=[scores],
                    start_to_close_timeout=timedelta(seconds=30),
                    retry_policy=SCORING_RETRY_POLICY,
                )
                workflow.logger.info("Metrics published to VictoriaMetrics")
            except ActivityError as e:
                workflow.logger.warning(f"Metrics push failed: {e}")
                errors.append(f"Metrics push failed: {str(e)}")
                # Non-critical: continue workflow

        # Step 3: Check for degradations
        alerts: List[Dict[str, Any]] = []
        if scores:
            try:
                alerts = await workflow.execute_activity(
                    check_for_degradations,
                    args=[scores],
                    start_to_close_timeout=timedelta(minutes=2),
                    retry_policy=SCORING_RETRY_POLICY,
                )
                workflow.logger.info(f"Degradation check complete: {len(alerts)} alerts")
            except ActivityError as e:
                workflow.logger.warning(f"Degradation check failed: {e}")
                errors.append(f"Degradation check failed: {str(e)}")
                # Non-critical: continue workflow

        # Step 4: Ping healthchecks.io (only if no critical errors)
        if not errors or len(errors) < len(["score_all_hubs"]):  # Allow partial failures
            try:
                await workflow.execute_activity(
                    ping_healthchecks,
                    start_to_close_timeout=timedelta(seconds=10),
                    retry_policy=SCORING_RETRY_POLICY,
                )
                workflow.logger.info("Healthchecks.io ping successful")
            except ActivityError as e:
                workflow.logger.warning(f"Healthchecks.io ping failed: {e}")
                errors.append(f"Healthchecks.io ping failed: {str(e)}")

        # Determine overall status
        if not errors:
            status = "success"
        elif scores:
            status = "partial_failure"
        else:
            status = "failure"

        return {
            "timestamp": workflow.now().isoformat(),
            "scores": scores,
            "alerts_triggered": len(alerts),
            "alerts": alerts,
            "status": status,
            "errors": errors if errors else None,
        }
