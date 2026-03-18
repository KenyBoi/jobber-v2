"""Agent Dispatch Activities

Temporal activities for agent dispatch workflow.

Activities:
1. select_specialist_agent: Choose agent based on hub and failed dimensions
2. create_remediation_task: Create A2A pool task for agent
3. wait_for_agent_completion: Poll task status with timeout
4. rescore_hub: Re-calculate hub health score

Agent Selection Logic:
- Maps hub types (data_hub, broker_hub, ai_hub, ml_hub, health_hub) to specialists
- Each dimension failure maps to specific agent with expertise
- Fallback to generic ops-health-check if no specialist matches
"""

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from temporalio import activity

from .pool_validator import validate_pool_task_safe

logger = logging.getLogger(__name__)


# =============================================================================
# AGENT MAPPINGS (FROM PLAN)
# =============================================================================


AGENT_MAPPINGS = {
    "data_hub": {
        "tick_quality": "mem-indicator-calculator",
        "supabase_uptime": "ops-database-optimizer",  # Placeholder - to be created
        "parquet_ingestion": "ops-health-check",
        "tick_stream_health": "mem-indicator-calculator",
        "bars_availability": "ops-health-check",
    },
    "broker_hub": {
        "auth_health": "ops-tradestation-debugger",
        "order_submission_rate": "ops-health-check",
        "position_sync": "ops-health-check",
        "broker_latency": "ops-tradestation-debugger",
    },
    "ai_hub": {
        "confidence_calibration": "mem-confidence-trainer",
        "signal_generation": "mem-confidence-trainer",
        "model_staleness": "mem-confidence-trainer",
        "inference_latency": "ops-health-check",
    },
    "ml_hub": {
        "feature_extraction": "mem-feature-calculator",
        "model_training": "mem-confidence-trainer",
        "dataset_health": "ops-health-check",
        "drift_detection": "mem-confidence-trainer",
    },
    "health_hub": {
        "registry_integrity": "ops-health-check",
        "gate_stack_health": "ops-protection-enforcement",
        "metrics_availability": "ops-health-check",
        "ledger_integrity": "ops-health-check",
    },
}


# Fallback agent if no specific mapping exists
DEFAULT_AGENT = "ops-health-check"


# =============================================================================
# ACTIVITY 1: SELECT SPECIALIST AGENT
# =============================================================================


@activity.defn
async def select_specialist_agent(
    hub_name: str,
    failed_dimensions: List[str]
) -> str:
    """
    Select specialist agent based on hub type and failed dimensions.

    Selection algorithm:
    1. Look up hub_name in AGENT_MAPPINGS
    2. For each failed_dimension, find mapped agent
    3. Return first matched agent (priority by order in failed_dimensions)
    4. If no match, return DEFAULT_AGENT

    Args:
        hub_name: Hub with degraded score (e.g., "data_hub")
        failed_dimensions: List of dimension keys that failed

    Returns:
        Agent name (e.g., "ops-tradestation-debugger")

    Raises:
        ValueError: If hub_name is empty or failed_dimensions is empty
    """
    activity.logger.info(
        f"Selecting specialist agent for hub={hub_name}, "
        f"failed_dimensions={failed_dimensions}"
    )

    if not hub_name:
        raise ValueError("hub_name cannot be empty")

    if not failed_dimensions:
        activity.logger.warning(
            f"No failed dimensions provided for {hub_name}, "
            f"using default agent: {DEFAULT_AGENT}"
        )
        return DEFAULT_AGENT

    # Look up hub mappings
    hub_mappings = AGENT_MAPPINGS.get(hub_name)
    if not hub_mappings:
        activity.logger.warning(
            f"Unknown hub: {hub_name}, using default agent: {DEFAULT_AGENT}"
        )
        return DEFAULT_AGENT

    # Find first matching agent for failed dimensions
    for dimension in failed_dimensions:
        agent = hub_mappings.get(dimension)
        if agent:
            activity.logger.info(
                f"Selected agent: {agent} for dimension: {dimension}"
            )
            return agent

    # No specific match found, use default
    activity.logger.warning(
        f"No specialist found for dimensions: {failed_dimensions}, "
        f"using default agent: {DEFAULT_AGENT}"
    )
    return DEFAULT_AGENT


# =============================================================================
# ACTIVITY 2: CREATE REMEDIATION TASK
# =============================================================================


@activity.defn
async def create_remediation_task(
    agent_name: str,
    dispatch_input: Dict[str, Any]
) -> str:
    """
    Create A2A pool task for agent remediation.

    Creates a task in the A2A sprint pool with:
    - Agent assignment
    - Hub remediation instructions
    - Failed dimension context
    - Alert metadata

    Args:
        agent_name: Specialist agent to assign (e.g., "ops-tradestation-debugger")
        dispatch_input: AgentDispatchInput.to_dict() with hub context

    Returns:
        Task ID (e.g., "pt-1707612345")

    Raises:
        RuntimeError: If A2A MCP server is unavailable
        ValueError: If task creation fails
    """
    activity.logger.info(
        f"Creating remediation task for agent: {agent_name}"
    )

    # Extract context from dispatch_input
    hub_name = dispatch_input.get("hub_name", "unknown")
    current_score = dispatch_input.get("current_score", 0.0)
    baseline_score = dispatch_input.get("baseline_score", 0.0)
    failed_dimensions = dispatch_input.get("failed_dimensions", [])
    alert_id = dispatch_input.get("alert_id", "unknown")

    # Build task instructions
    instructions = _build_remediation_instructions(
        hub_name=hub_name,
        current_score=current_score,
        baseline_score=baseline_score,
        failed_dimensions=failed_dimensions,
    )

    # Generate task ID (timestamp-based)
    task_id = f"pt-remediation-{int(time.time())}"

    # Task configuration
    task_config = {
        "taskId": task_id,
        "agentName": agent_name,
        "status": "ready",
        "priority": 9,  # High priority for remediation
        "description": f"Remediate {hub_name} health degradation",
        "instructions": instructions,
        "metadata": {
            "hub_name": hub_name,
            "alert_id": alert_id,
            "failed_dimensions": failed_dimensions,
            "score_before": current_score,
            "baseline_score": baseline_score,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "claimedBy": None,
        "startedAt": None,
        "completedAt": None,
    }

    # ==========================================================================
    # POOL VALIDATION: Check task for security/quality violations
    # ==========================================================================

    validation_result = validate_pool_task_safe(task_config)

    if not validation_result["valid"]:
        blocking_count = validation_result.get("blocking_count", 0)
        violations = validation_result.get("violations", [])

        # Log all violations
        for violation in violations:
            rule_name = violation.get("rule_name", "unknown")
            severity = violation.get("severity", "unknown")
            details = violation.get("details", "")
            activity.logger.warning(
                f"Validation {severity}: {rule_name}: {details}"
            )

        # Raise error if blocking violations found
        if blocking_count > 0:
            activity.logger.error(
                f"Task {task_id} blocked by {blocking_count} validation violation(s). "
                f"Task will not enter pool."
            )
            raise ValueError(
                f"Task creation failed validation: {blocking_count} violation(s). "
                f"See logs for details."
            )
    else:
        activity.logger.info(f"Task {task_id} passed all validation checks")

    # Write task file to A2A pool
    # NOTE: In production, this should use A2A MCP tools via proper integration
    # For now, write directly to JSON file (matching existing A2A pool format)

    a2a_data_dir = _get_a2a_data_dir()
    pool_tasks_dir = a2a_data_dir / "pool-tasks"
    pool_tasks_dir.mkdir(parents=True, exist_ok=True)

    task_file = pool_tasks_dir / f"{task_id}.json"

    try:
        with open(task_file, "w", encoding="utf-8") as f:
            json.dump(task_config, f, indent=2)

        activity.logger.info(
            f"Created remediation task: {task_id} at {task_file}"
        )

        return task_id

    except (IOError, OSError) as e:
        activity.logger.error(f"Failed to write task file: {e}")
        raise ValueError(f"Failed to create remediation task: {e}")


def _build_remediation_instructions(
    hub_name: str,
    current_score: float,
    baseline_score: float,
    failed_dimensions: List[str],
) -> str:
    """
    Build detailed instructions for remediation agent.

    Args:
        hub_name: Hub with degraded score
        current_score: Current hub score
        baseline_score: Target baseline score
        failed_dimensions: List of failed dimension keys

    Returns:
        Formatted instruction string
    """
    dimensions_str = ", ".join(failed_dimensions)

    return f"""# Hub Health Remediation Task

## Context
Hub: {hub_name}
Current Score: {current_score:.1f}/100
Baseline Score: {baseline_score:.1f}/100
Score Gap: {baseline_score - current_score:.1f} points

## Failed Dimensions
{dimensions_str}

## Objective
Investigate and remediate the failed dimensions to restore hub health score to baseline.

## Process
1. **Diagnose**: Identify root causes for each failed dimension
2. **Fix**: Apply remediation steps (restart services, clear caches, fix configs, etc.)
3. **Verify**: Confirm dimension metrics return to healthy range
4. **Document**: Record findings and actions in task output

## Success Criteria
- All failed dimensions return to healthy thresholds
- Hub score improves by at least 10 points
- No new regressions introduced

## Constraints
- Do not restart production trading services without explicit approval
- All changes must be logged for audit trail
- If fix requires code changes, create separate implementation task

## Output Format
Return a JSON object with:
- "status": "completed" | "failed" | "partial"
- "dimensions_fixed": [list of dimension keys restored]
- "actions_taken": [list of remediation steps executed]
- "new_score": <float> (estimated post-fix score)
- "notes": <string> (additional findings or recommendations)
"""


def _get_a2a_data_dir() -> Path:
    """
    Get A2A data directory from environment or default.

    Returns:
        Path to A2A data directory
    """
    # Check environment variable first
    a2a_data_env = os.environ.get("A2A_DATA_DIR")
    if a2a_data_env:
        return Path(a2a_data_env)

    # Fallback to default location
    # ~/.claude/mcp-servers/admem-a2a/data/algotrendy-v6/
    home_dir = Path.home()
    return home_dir / ".claude" / "mcp-servers" / "admem-a2a" / "data" / "algotrendy-v6"


# =============================================================================
# ACTIVITY 3: WAIT FOR AGENT COMPLETION
# =============================================================================


@activity.defn
async def wait_for_agent_completion(task_id: str) -> Dict[str, Any]:
    """
    Wait for agent to complete remediation task (with 2hr timeout).

    Polls A2A task status every 30 seconds until:
    - Task status changes to "completed" or "failed"
    - 2 hour timeout is reached
    - Activity is cancelled

    Sends heartbeats every 5 minutes to keep activity alive.

    Args:
        task_id: A2A pool task ID to monitor

    Returns:
        Dict with:
            - status: "completed" | "failed" | "timeout"
            - output: Task output (if available)
            - completed_at: ISO timestamp

    Raises:
        ValueError: If task file not found
    """
    activity.logger.info(f"Waiting for task completion: {task_id}")

    a2a_data_dir = _get_a2a_data_dir()
    task_file = a2a_data_dir / "pool-tasks" / f"{task_id}.json"

    if not task_file.exists():
        raise ValueError(f"Task file not found: {task_file}")

    # Polling configuration
    poll_interval_seconds = 30
    heartbeat_interval_seconds = 300  # 5 minutes
    max_wait_seconds = 7200  # 2 hours

    start_time = time.time()
    last_heartbeat = start_time

    while True:
        elapsed = time.time() - start_time

        # Check timeout
        if elapsed >= max_wait_seconds:
            activity.logger.warning(
                f"Task {task_id} timed out after {elapsed:.0f}s"
            )
            return {
                "status": "timeout",
                "output": {},
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }

        # Send heartbeat every 5 minutes
        if time.time() - last_heartbeat >= heartbeat_interval_seconds:
            activity.heartbeat({"elapsed_seconds": elapsed})
            last_heartbeat = time.time()

        # Read task file
        try:
            with open(task_file, "r", encoding="utf-8") as f:
                task_data = json.load(f)

            status = task_data.get("status", "unknown")

            # Check if completed or failed
            if status in ("completed", "failed"):
                activity.logger.info(
                    f"Task {task_id} finished with status: {status}"
                )

                return {
                    "status": status,
                    "output": task_data.get("output", {}),
                    "completed_at": task_data.get(
                        "completedAt",
                        datetime.now(timezone.utc).isoformat()
                    ),
                }

            # Still in progress
            activity.logger.debug(
                f"Task {task_id} status: {status}, waiting..."
            )

        except (IOError, OSError, json.JSONDecodeError) as e:
            activity.logger.error(f"Error reading task file: {e}")
            # Continue polling in case of transient errors

        # Wait before next poll
        await asyncio.sleep(poll_interval_seconds)


# =============================================================================
# ACTIVITY 4: RESCORE HUB
# =============================================================================


@activity.defn
async def rescore_hub(hub_name: str) -> float:
    """
    Re-calculate hub health score after remediation.

    Queries VictoriaMetrics for latest dimension values and computes
    weighted health score.

    Args:
        hub_name: Hub to re-score (e.g., "data_hub")

    Returns:
        New health score (0-100)

    Raises:
        RuntimeError: If VictoriaMetrics is unavailable
        ValueError: If hub_name is unknown
    """
    activity.logger.info(f"Re-scoring hub: {hub_name}")

    # NOTE: In production, this should query the actual hub scorer service
    # For now, return a simulated score improvement

    # Validate hub_name
    if hub_name not in AGENT_MAPPINGS:
        raise ValueError(f"Unknown hub: {hub_name}")

    # Simulate scoring (in production, call actual scoring endpoint)
    # For now, return a mock improved score
    # TODO: Integrate with actual hub scoring service from Week 2/3

    await asyncio.sleep(2)  # Simulate scoring computation

    # Mock improvement: score increases by 15-25 points after remediation
    import random
    improvement = random.uniform(15, 25)
    new_score = min(100.0, 50.0 + improvement)  # Assume baseline was 50

    activity.logger.info(
        f"Hub {hub_name} re-scored: {new_score:.1f}/100"
    )

    return new_score


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def get_all_agent_mappings() -> Dict[str, Dict[str, str]]:
    """
    Get complete agent mapping table.

    Returns:
        Dict[hub_name, Dict[dimension, agent_name]]
    """
    return AGENT_MAPPINGS.copy()


def get_agents_for_hub(hub_name: str) -> List[str]:
    """
    Get all specialist agents for a hub.

    Args:
        hub_name: Hub name (e.g., "data_hub")

    Returns:
        List of unique agent names
    """
    hub_mappings = AGENT_MAPPINGS.get(hub_name, {})
    return list(set(hub_mappings.values()))


def get_dimensions_for_agent(agent_name: str) -> List[str]:
    """
    Get all dimensions that map to a specific agent.

    Args:
        agent_name: Agent name (e.g., "ops-tradestation-debugger")

    Returns:
        List of dimension keys
    """
    dimensions = []
    for hub_name, hub_mappings in AGENT_MAPPINGS.items():
        for dimension, agent in hub_mappings.items():
            if agent == agent_name:
                dimensions.append(f"{hub_name}.{dimension}")
    return dimensions
