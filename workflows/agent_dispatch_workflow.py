"""Agent Dispatch Workflow

Automatically dispatches specialist agents when hub scores degrade below baseline.

This workflow orchestrates:
1. Hub health degradation detection
2. Specialist agent selection based on failed dimensions
3. A2A remediation task creation
4. Agent execution monitoring (2hr timeout)
5. Hub re-scoring to measure improvement

Triggered by:
- VictoriaMetrics alerts via vmalert webhooks
- Manual invocation for testing
- Scheduled health checks (hourly)

Key features:
- Automatic agent selection based on hub type and failure dimensions
- A2A pool integration for task dispatch
- Long-running execution support (up to 2 hours)
- Score improvement tracking (before/after)
- Graceful failure handling
"""

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Dict, List, Optional
import logging

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError

with workflow.unsafe.imports_passed_through():
    from .dispatch_activities import (
        select_specialist_agent,
        create_remediation_task,
        wait_for_agent_completion,
        rescore_hub,
    )

logger = logging.getLogger(__name__)


# =============================================================================
# INPUT/OUTPUT DATA CLASSES
# =============================================================================


@dataclass
class AgentDispatchInput:
    """
    Input for agent dispatch workflow.

    Attributes:
        hub_name: Name of the hub with degraded score (e.g., "data_hub", "broker_hub")
        current_score: Current hub health score (0-100)
        baseline_score: Expected baseline score (0-100)
        failed_dimensions: List of dimension keys that failed (e.g., ["tick_quality", "supabase_uptime"])
        alert_id: Unique identifier for the alert that triggered dispatch
        metadata: Optional additional context (alert details, timestamp, etc.)
    """
    hub_name: str
    current_score: float
    baseline_score: float
    failed_dimensions: List[str]
    alert_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict"""
        return {
            "hub_name": self.hub_name,
            "current_score": self.current_score,
            "baseline_score": self.baseline_score,
            "failed_dimensions": self.failed_dimensions,
            "alert_id": self.alert_id,
            "metadata": self.metadata,
        }


@dataclass
class AgentDispatchResult:
    """
    Result of agent dispatch workflow.

    Attributes:
        alert_id: Alert ID that triggered this dispatch
        hub_name: Hub that was targeted
        agent_name: Specialist agent that was selected
        task_id: A2A pool task ID created for remediation
        remediation_status: Status of remediation ("completed", "failed", "timeout")
        score_before: Hub score before remediation
        score_after: Hub score after remediation
        improvement: Score improvement (score_after - score_before)
        duration_seconds: Total workflow duration
        error_message: Error details if remediation failed
    """
    alert_id: str
    hub_name: str
    agent_name: str
    task_id: Optional[str]
    remediation_status: str
    score_before: float
    score_after: float
    improvement: float
    duration_seconds: float
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict"""
        return {
            "alert_id": self.alert_id,
            "hub_name": self.hub_name,
            "agent_name": self.agent_name,
            "task_id": self.task_id,
            "remediation_status": self.remediation_status,
            "score_before": self.score_before,
            "score_after": self.score_after,
            "improvement": self.improvement,
            "duration_seconds": self.duration_seconds,
            "error_message": self.error_message,
        }


# =============================================================================
# WORKFLOW DEFINITION
# =============================================================================


@workflow.defn
class AgentDispatchWorkflow:
    """
    Temporal workflow for automated agent dispatch on hub health degradation.

    Workflow steps:
    1. Select specialist agent based on hub type and failed dimensions
    2. Create A2A remediation task with proper context
    3. Wait for agent to complete task (2hr timeout)
    4. Re-score hub to measure improvement
    5. Return result with before/after metrics

    Example usage:
        await client.execute_workflow(
            AgentDispatchWorkflow.run,
            AgentDispatchInput(
                hub_name="data_hub",
                current_score=45.0,
                baseline_score=80.0,
                failed_dimensions=["tick_quality", "supabase_uptime"],
                alert_id="alert-1707612345",
            ),
            id=f"agent-dispatch-{alert_id}",
            task_queue="agent-dispatch",
        )
    """

    @workflow.run
    async def run(self, input: AgentDispatchInput) -> AgentDispatchResult:
        """
        Execute agent dispatch workflow.

        Args:
            input: AgentDispatchInput with hub degradation details

        Returns:
            AgentDispatchResult with remediation outcome
        """
        start_time = workflow.now()

        workflow.logger.info(
            f"[{input.alert_id}] Starting agent dispatch for hub: {input.hub_name}, "
            f"score: {input.current_score}/{input.baseline_score}, "
            f"failed dimensions: {input.failed_dimensions}"
        )

        # Default result in case of early failure
        result = AgentDispatchResult(
            alert_id=input.alert_id,
            hub_name=input.hub_name,
            agent_name="unknown",
            task_id=None,
            remediation_status="failed",
            score_before=input.current_score,
            score_after=input.current_score,
            improvement=0.0,
            duration_seconds=0.0,
        )

        try:
            # Step 1: Select specialist agent (30s timeout)
            workflow.logger.info(
                f"[{input.alert_id}] Step 1: Selecting specialist agent"
            )

            agent_name = await workflow.execute_activity(
                select_specialist_agent,
                args=[input.hub_name, input.failed_dimensions],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(seconds=1),
                    maximum_attempts=3,
                    backoff_coefficient=2.0,
                ),
            )

            result.agent_name = agent_name
            workflow.logger.info(
                f"[{input.alert_id}] Selected agent: {agent_name}"
            )

            # Step 2: Create A2A remediation task (1min timeout)
            workflow.logger.info(
                f"[{input.alert_id}] Step 2: Creating remediation task"
            )

            task_id = await workflow.execute_activity(
                create_remediation_task,
                args=[agent_name, input.to_dict()],
                start_to_close_timeout=timedelta(minutes=1),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(seconds=2),
                    maximum_attempts=3,
                    backoff_coefficient=2.0,
                ),
            )

            result.task_id = task_id
            workflow.logger.info(
                f"[{input.alert_id}] Created task: {task_id}"
            )

            # Step 3: Wait for agent completion (2hr timeout)
            workflow.logger.info(
                f"[{input.alert_id}] Step 3: Waiting for agent completion (2hr timeout)"
            )

            completion_result = await workflow.execute_activity(
                wait_for_agent_completion,
                args=[task_id],
                start_to_close_timeout=timedelta(hours=2),
                schedule_to_close_timeout=timedelta(hours=2, minutes=5),
                heartbeat_timeout=timedelta(minutes=5),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(seconds=10),
                    maximum_attempts=2,  # Limited retries for long-running activity
                    backoff_coefficient=1.5,
                ),
            )

            result.remediation_status = completion_result.get("status", "unknown")
            workflow.logger.info(
                f"[{input.alert_id}] Agent completed with status: {result.remediation_status}"
            )

            # Step 4: Re-score hub (5min timeout)
            workflow.logger.info(
                f"[{input.alert_id}] Step 4: Re-scoring hub"
            )

            new_score = await workflow.execute_activity(
                rescore_hub,
                args=[input.hub_name],
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=RetryPolicy(
                    initial_interval=timedelta(seconds=5),
                    maximum_attempts=3,
                    backoff_coefficient=2.0,
                ),
            )

            result.score_after = new_score
            result.improvement = new_score - input.current_score

            workflow.logger.info(
                f"[{input.alert_id}] Score improvement: "
                f"{input.current_score:.1f} → {new_score:.1f} "
                f"(+{result.improvement:.1f})"
            )

            # Calculate duration
            end_time = workflow.now()
            result.duration_seconds = (end_time - start_time).total_seconds()

            workflow.logger.info(
                f"[{input.alert_id}] Workflow completed successfully in "
                f"{result.duration_seconds:.1f}s"
            )

            return result

        except ActivityError as e:
            workflow.logger.error(
                f"[{input.alert_id}] Activity error: {e}"
            )
            result.error_message = f"Activity error: {str(e)}"
            result.remediation_status = "failed"

            # Calculate duration even on failure
            end_time = workflow.now()
            result.duration_seconds = (end_time - start_time).total_seconds()

            return result

        except Exception as e:
            workflow.logger.exception(
                f"[{input.alert_id}] Unexpected error: {e}"
            )
            result.error_message = f"Unexpected error: {str(e)}"
            result.remediation_status = "failed"

            # Calculate duration even on failure
            end_time = workflow.now()
            result.duration_seconds = (end_time - start_time).total_seconds()

            return result


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def create_dispatch_input(
    hub_name: str,
    current_score: float,
    baseline_score: float,
    failed_dimensions: List[str],
    alert_id: str,
    **metadata
) -> AgentDispatchInput:
    """
    Helper to create AgentDispatchInput.

    Args:
        hub_name: Hub name (e.g., "data_hub")
        current_score: Current score (0-100)
        baseline_score: Expected score (0-100)
        failed_dimensions: List of failed dimension keys
        alert_id: Unique alert identifier
        **metadata: Additional context

    Returns:
        AgentDispatchInput
    """
    return AgentDispatchInput(
        hub_name=hub_name,
        current_score=current_score,
        baseline_score=baseline_score,
        failed_dimensions=failed_dimensions,
        alert_id=alert_id,
        metadata=metadata,
    )
