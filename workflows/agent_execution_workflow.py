"""Agent Execution Workflow for Scheduled/Cron Agents

This workflow provides a simplified interface for executing agents on a schedule.
Designed for use with Temporal cron schedules for agents like:
- ops-health-check (hourly)
- ops-deploy-gap-analysis (daily)
- mem-confidence-trainer (weekly)

Key features:
- Simple interface: agent_name + config dict
- Automatic retry: 3 attempts with 30s backoff
- 1 hour execution timeout
- Langfuse integration for observability
- Graceful failure handling (doesn't crash cron schedule)
"""

from datetime import timedelta
from typing import Dict, Any
import logging

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError

with workflow.unsafe.imports_passed_through():
    # Import from main workflows package (consolidated)
    from .shared_agents import (
        AgentExecutionConfig,
        AgentExecutionStatus,
    )
    # Agent activities from temporal-project (to be implemented)
    # For now, use execute_agent_task from a2a_sprint_activities
    from .a2a_sprint_activities import execute_agent_task

logger = logging.getLogger(__name__)


# Retry policy for scheduled agents (as per Task 4.1 spec)
SCHEDULED_AGENT_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=30),
    maximum_interval=timedelta(minutes=5),
    backoff_coefficient=2.0,
    non_retryable_error_types=[
        "ValueError",         # Invalid configuration
        "PermissionError",    # Access denied
        "FileNotFoundError",  # Missing required files
    ]
)


@workflow.defn
class AgentExecutionWorkflow:
    """
    Generic workflow for scheduled agent execution.

    This workflow is optimized for cron-scheduled agents that run periodically
    to perform maintenance, monitoring, or training tasks.

    Example usage with cron:
        await client.start_workflow(
            AgentExecutionWorkflow.run,
            args=["ops-health-check", {
                "check_gates": True,
                "check_strategies": True,
                "check_broker_connection": True
            }],
            id="ops-health-check-cron",
            task_queue="agent-execution",
            cron_schedule="0 * * * *",  # Every hour
        )
    """

    @workflow.run
    async def run(self, agent_name: str, agent_config: dict) -> dict:
        """
        Execute an agent with observability and fault tolerance.

        Args:
            agent_name: Name of the agent to execute (e.g., "ops-health-check")
            agent_config: Agent-specific configuration parameters

        Returns:
            Execution result dict containing:
                - reference_id: Unique execution identifier
                - agent_name: Name of executed agent
                - status: AgentExecutionStatus value
                - output: Agent execution output
                - error_message: Error details (if failed)
                - started_at: Execution start timestamp
                - completed_at: Execution completion timestamp
                - duration_seconds: Total execution time
                - langfuse_trace_url: Link to Langfuse trace (if available)
                - metrics: Additional execution metrics
        """
        workflow.logger.info(
            f"Starting scheduled execution of agent: {agent_name}"
        )

        # Generate a unique reference ID for this execution
        execution_time = workflow.now()
        reference_id = f"{agent_name}-{int(execution_time.timestamp())}"

        try:
            # Build execution config for agent
            # AgentExecutionConfig expects: task_id, agent_name, instructions, parameters
            exec_config = AgentExecutionConfig(
                task_id=reference_id,
                agent_name=agent_name,
                instructions=f"Scheduled execution of {agent_name}",
                parameters=agent_config,
                timeout_minutes=60,  # 1 hour timeout as per spec
            )

            workflow.logger.info(f"[{reference_id}] Executing agent activity")

            # Execute the agent via execute_agent_task activity
            result_dict = await workflow.execute_activity(
                execute_agent_task,
                exec_config,
                start_to_close_timeout=timedelta(hours=1),  # 1 hour as per spec
                schedule_to_close_timeout=timedelta(hours=2),  # Buffer for retries
                retry_policy=SCHEDULED_AGENT_RETRY,
                heartbeat_timeout=timedelta(minutes=10),
            )

            # Convert result dict to expected format
            result = {
                "reference_id": result_dict.get("reference_id", reference_id),
                "status": result_dict.get("status"),
                "output": result_dict.get("output"),
                "error_message": result_dict.get("error_message"),
                "started_at": result_dict.get("started_at"),
                "completed_at": result_dict.get("completed_at"),
                "duration_seconds": result_dict.get("duration_seconds"),
                "metrics": result_dict.get("metrics", {}),
            }

            status = result.get("status", "unknown")
            workflow.logger.info(
                f"[{reference_id}] Agent execution completed: status={status}"
            )

            # Step 4: Handle failures gracefully (log but don't crash cron)
            if status == AgentExecutionStatus.FAILED.value:
                workflow.logger.error(
                    f"[{reference_id}] Agent execution failed: "
                    f"{result.get('error_message', 'Unknown error')}"
                )

                # Notify on failure (best effort, don't block)
                try:
                    await workflow.execute_activity_method(
                        AgentActivities.notify_on_failure,
                        agent_name,
                        result.get("error_message", "Execution failed"),
                        start_to_close_timeout=timedelta(minutes=1),
                    )
                except Exception as notify_error:
                    workflow.logger.warning(
                        f"[{reference_id}] Failed to send failure notification: "
                        f"{notify_error}"
                    )

            return result

        except ActivityError as e:
            workflow.logger.error(
                f"[{reference_id}] Activity error during execution: {e}"
            )

            # Attempt to send failure notification
            try:
                await workflow.execute_activity_method(
                    AgentActivities.notify_on_failure,
                    agent_name,
                    f"Activity error: {str(e)}",
                    start_to_close_timeout=timedelta(minutes=1),
                )
            except (OSError, IOError, ConnectionError, TimeoutError):
                workflow.logger.warning(
                    f"[{reference_id}] Notification also failed"
                )

            # Return failure result instead of raising (keeps cron schedule alive)
            return {
                "reference_id": reference_id,
                "agent_name": agent_name,
                "status": AgentExecutionStatus.FAILED.value,
                "error_message": f"Activity error: {str(e)}",
                "started_at": execution_time.isoformat(),
                "completed_at": workflow.now().isoformat(),
                "duration_seconds": (
                    workflow.now() - execution_time
                ).total_seconds(),
                "output": {},
                "artifacts": [],
                "langfuse_trace_url": None,
                "metrics": {
                    "error_type": type(e).__name__,
                    "retry_count": getattr(e, "retry_count", 0),
                }
            }

        except Exception as e:
            workflow.logger.exception(
                f"[{reference_id}] Unexpected error during execution: {e}"
            )

            # Return failure result for unexpected errors too
            return {
                "reference_id": reference_id,
                "agent_name": agent_name,
                "status": AgentExecutionStatus.FAILED.value,
                "error_message": f"Unexpected error: {str(e)}",
                "started_at": execution_time.isoformat(),
                "completed_at": workflow.now().isoformat(),
                "duration_seconds": (
                    workflow.now() - execution_time
                ).total_seconds(),
                "output": {},
                "artifacts": [],
                "langfuse_trace_url": None,
                "metrics": {
                    "error_type": type(e).__name__,
                }
            }


# Example usage configurations for common scheduled agents

def get_ops_health_check_config() -> dict:
    """Configuration for ops-health-check agent (run hourly)"""
    return {
        "check_gates": True,
        "check_strategies": True,
        "check_broker_connection": True,
        "check_registry": True,
        "check_intent_emission": True,
    }


def get_ops_deploy_gap_analysis_config() -> dict:
    """Configuration for ops-deploy-gap-analysis agent (run daily)"""
    return {
        "local_path": r"C:\Users\kenne\algotrendy\algotrendy-v6",
        "vps_path": "/opt/algotrendy",
        "compare_files": True,
        "compare_config": True,
        "generate_report": True,
    }


def get_mem_confidence_trainer_config(mode: str = "drift") -> dict:
    """Configuration for mem-confidence-trainer agent (run weekly)

    Task 4.4 requirements:
    - epochs=300
    - learning_rate=0.05
    - detect_drift=True
    """
    return {
        "mode": mode,  # "train", "validate", or "drift"
        "project_path": r"C:\Users\kenne\algotrendy\algotrendy-v6",
        "ledger_path": "ledgers/historical/futures_positions_vps.jsonl",
        "model_output_dir": "models/confidence/",
        "epochs": 300,  # Task 4.4: 300 epochs
        "learning_rate": 0.05,  # Task 4.4: 0.05 learning rate
        "hidden_dim": 128,
        "batch_size": 32,
        "train_split": 0.8,
        "early_stopping_patience": 30,
        "upload_to_b2": True,
        "detect_drift": True,  # Task 4.4: drift detection enabled
        "alert_on_degradation": True,
    }


# Cron schedule reference (for documentation)
CRON_SCHEDULES = {
    "ops-health-check": "0 * * * *",          # Every hour
    "ops-deploy-gap-analysis": "0 1 * * *",   # Daily at 1am
    "mem-confidence-trainer": "0 2 * * 0",    # Sundays at 2am (weekly)
}
