"""
Hardened Pipeline -- Stage 4: Agent Execution

Temporal activity that wraps agent execution with:
- Complexity-based timeouts (small=1h, medium=2h, large=4h)
- Heartbeat monitoring (60s interval, 5min stale threshold)
- Retry logic (up to max_retries_per_task from config)
- Pool task status updates (claimed -> working -> completed/failed)
- Dependency resolution on completion (unblocks downstream tasks)

Integration points:
- Agent execution: a2a_sprint_activities.execute_agent_task
- Pool task I/O: same JSON file pattern as Stage 2/3
- Shared models: shared_agents.AgentExecutionConfig
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from temporalio import activity

from .pipeline_config import HardenedPipelineConfig, get_default_config
from .pipeline_types import TaskResult
from .shared_agents import (
    AgentExecutionConfig,
    AgentExecutionStatus,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# EXECUTION ACTIVITY
# ════════════════════════════════════════════════════════════


@activity.defn
async def execute_pool_task(
    task_dict: dict[str, Any],
    claim_dict: dict[str, Any],
    config_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a single pool task via the assigned agent.

    This activity:
    1. Marks the pool task as "working"
    2. Builds an AgentExecutionConfig from claim + task data
    3. Invokes execute_agent_task with complexity-based timeout
    4. Updates pool task with results (completed/failed)
    5. Resolves dependencies to unblock downstream tasks

    Args:
        task_dict: Pool task data (from pool-tasks/{id}.json).
        claim_dict: Serialized ClaimReceipt from Stage 3.
        config_dict: Optional serialized HardenedPipelineConfig.

    Returns:
        Serialized TaskResult.
    """
    config = _config_from_dict(config_dict)
    a2a_data = Path(config.a2a_data_dir)
    pool_tasks_dir = a2a_data / "pool-tasks"

    task_id = task_dict["id"]

    # ── Load full task data from pool-tasks JSON ───────────
    # The workflow passes minimal task_data; we need the full JSON
    # (including 'input' field with instructions) from disk.
    full_task_file = pool_tasks_dir / f"{task_id}.json"
    if full_task_file.exists():
        full_task = json.loads(full_task_file.read_text(encoding="utf-8"))
        # Merge: full disk data wins, but keep any workflow-provided overrides
        for key in ("metadata", "estimatedComplexity", "sprintId"):
            if key in task_dict and key not in full_task:
                full_task[key] = task_dict[key]
        task_dict = full_task

    task_num = task_dict.get("metadata", {}).get("task_num", "")
    agent_name = claim_dict["agent_name"]
    complexity = task_dict.get("estimatedComplexity", "medium")

    started_at = datetime.now()

    # ── Mark task as working ───────────────────────────────
    _update_pool_task_status(pool_tasks_dir, task_id, "working", agent_name)
    logger.info(f"Task {task_id} ({task_num}) started by {agent_name}")

    # ── Build execution config ─────────────────────────────
    timeout_hours = config.complexity_timeout_hours.get(complexity, 2)
    timeout_minutes = timeout_hours * 60

    exec_config = AgentExecutionConfig(
        task_id=task_id,
        agent_name=agent_name,
        instructions=task_dict.get("input", task_dict.get("description", "")),
        parameters={
            "task_num": task_num,
            "sprint_id": task_dict.get("sprintId", ""),
            "pipeline_id": task_dict.get("metadata", {}).get("pipeline_id", ""),
            "file_scope": task_dict.get("fileScope", []),
            "complexity": complexity,
            "priority": task_dict.get("priority", 5),
        },
        file_scope=task_dict.get("fileScope", []),
        metadata=task_dict.get("metadata", {}),
        timeout_minutes=timeout_minutes,
        retry_max_attempts=1,  # Pipeline handles retries at a higher level
        heartbeat_interval_seconds=config.heartbeat_interval_seconds,
    )

    # ── Execute agent ──────────────────────────────────────
    try:
        # Import here to avoid circular imports at module level
        from .a2a_sprint_activities import execute_agent_task

        # Direct function call — activities cannot schedule other activities
        # in Temporal's SDK. Both functions run in the same worker process,
        # so heartbeats from the parent activity context propagate correctly.
        result_dict = await execute_agent_task(exec_config)

        completed_at = datetime.now()
        wall_clock = (completed_at - started_at).total_seconds()

        # Parse execution result
        status = result_dict.get("status", "")
        is_success = status in (
            AgentExecutionStatus.COMPLETED.value,
            "completed",
        )

        if is_success:
            _update_pool_task_completed(
                pool_tasks_dir, task_id,
                output=result_dict.get("output", {}),
                modified_files=result_dict.get("modified_files", []),
            )
            # Resolve dependencies for downstream tasks
            _resolve_dependencies(pool_tasks_dir, task_id)
            logger.info(
                f"Task {task_id} completed by {agent_name} "
                f"in {wall_clock:.0f}s"
            )
        else:
            error_msg = result_dict.get("error_message", "Unknown failure")
            _update_pool_task_failed(pool_tasks_dir, task_id, error_msg)
            logger.warning(
                f"Task {task_id} failed by {agent_name}: {error_msg}"
            )

        task_result = TaskResult(
            pool_task_id=task_id,
            task_num=task_num,
            agent_name=agent_name,
            status="completed" if is_success else "failed",
            output=json.dumps(result_dict.get("output", {})),
            artifacts=result_dict.get("artifacts", []),
            files_changed=result_dict.get("modified_files", []),
            tests_written=result_dict.get("output", {}).get("tests_written", 0),
            tests_passed=result_dict.get("output", {}).get("tests_passed", 0),
            tests_failed=result_dict.get("output", {}).get("tests_failed", 0),
            wall_clock_seconds=wall_clock,
            retry_count=result_dict.get("retry_count", 0),
            error_message=result_dict.get("error_message"),
            completed_at=completed_at.isoformat(),
        )

    except Exception as e:
        completed_at = datetime.now()
        wall_clock = (completed_at - started_at).total_seconds()
        error_msg = f"{type(e).__name__}: {e}"

        _update_pool_task_failed(pool_tasks_dir, task_id, error_msg)
        logger.error(f"Task {task_id} execution error: {error_msg}")

        task_result = TaskResult(
            pool_task_id=task_id,
            task_num=task_num,
            agent_name=agent_name,
            status="failed",
            output="",
            error_message=error_msg,
            wall_clock_seconds=wall_clock,
            completed_at=completed_at.isoformat(),
        )

    return {
        "pool_task_id": task_result.pool_task_id,
        "task_num": task_result.task_num,
        "agent_name": task_result.agent_name,
        "status": task_result.status,
        "output": task_result.output,
        "artifacts": task_result.artifacts,
        "files_changed": task_result.files_changed,
        "tests_written": task_result.tests_written,
        "tests_passed": task_result.tests_passed,
        "tests_failed": task_result.tests_failed,
        "wall_clock_seconds": task_result.wall_clock_seconds,
        "retry_count": task_result.retry_count,
        "error_message": task_result.error_message,
        "completed_at": task_result.completed_at,
    }


# ════════════════════════════════════════════════════════════
# POOL TASK STATUS UPDATES
# ════════════════════════════════════════════════════════════


def _update_pool_task_status(
    pool_tasks_dir: Path,
    task_id: str,
    status: str,
    agent_name: str | None = None,
) -> None:
    """Update pool task status in JSON file."""
    task_file = pool_tasks_dir / f"{task_id}.json"
    if not task_file.exists():
        logger.warning(f"Pool task file not found: {task_file}")
        return

    data = json.loads(task_file.read_text(encoding="utf-8"))
    data["status"] = status
    data["updatedAt"] = datetime.now().isoformat()
    if agent_name:
        data["workingAgent"] = agent_name
    if status == "working":
        data["startedAt"] = datetime.now().isoformat()

    task_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _update_pool_task_completed(
    pool_tasks_dir: Path,
    task_id: str,
    output: dict[str, Any] | None = None,
    modified_files: list[str] | None = None,
) -> None:
    """Mark pool task as completed with results."""
    task_file = pool_tasks_dir / f"{task_id}.json"
    if not task_file.exists():
        return

    data = json.loads(task_file.read_text(encoding="utf-8"))
    data["status"] = "completed"
    data["completedAt"] = datetime.now().isoformat()
    data["updatedAt"] = datetime.now().isoformat()
    if output:
        data["output"] = output
    if modified_files:
        data["modifiedFiles"] = modified_files

    task_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _update_pool_task_failed(
    pool_tasks_dir: Path,
    task_id: str,
    error_message: str,
) -> None:
    """Mark pool task as failed with error details."""
    task_file = pool_tasks_dir / f"{task_id}.json"
    if not task_file.exists():
        return

    data = json.loads(task_file.read_text(encoding="utf-8"))
    data["status"] = "failed"
    data["failedAt"] = datetime.now().isoformat()
    data["updatedAt"] = datetime.now().isoformat()
    data["errorMessage"] = error_message

    task_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ════════════════════════════════════════════════════════════
# DEPENDENCY RESOLUTION
# ════════════════════════════════════════════════════════════


def _resolve_dependencies(pool_tasks_dir: Path, completed_task_id: str) -> int:
    """Unblock tasks whose dependencies are now satisfied.

    When a task completes, find all blocked tasks that depend on it.
    If ALL of a blocked task's dependencies are now completed, promote
    it to "ready".

    Returns the number of tasks promoted to ready.
    """
    promoted = 0

    for task_file in pool_tasks_dir.glob("pt-*.json"):
        try:
            data = json.loads(task_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        if data.get("status") != "blocked":
            continue

        depends_on = data.get("dependsOn", [])
        if completed_task_id not in depends_on:
            continue

        # Check if ALL dependencies are now completed
        all_resolved = True
        for dep_id in depends_on:
            dep_file = pool_tasks_dir / f"{dep_id}.json"
            if not dep_file.exists():
                all_resolved = False
                break
            dep_data = json.loads(dep_file.read_text(encoding="utf-8"))
            if dep_data.get("status") != "completed":
                all_resolved = False
                break

        if all_resolved:
            data["status"] = "ready"
            data["blockedReason"] = None
            data["updatedAt"] = datetime.now().isoformat()
            task_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            promoted += 1
            logger.info(
                f"Dependency resolved: {data['id']} promoted to ready "
                f"(was blocked on {completed_task_id})"
            )

    if promoted:
        logger.info(f"Dependency resolution: {promoted} tasks promoted to ready")
    return promoted


# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════


def _config_from_dict(d: dict[str, Any] | None) -> HardenedPipelineConfig:
    """Reconstruct config from dict or return defaults."""
    if not d:
        return get_default_config()
    return HardenedPipelineConfig(**d)
