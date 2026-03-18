"""
Hardened Pipeline -- Stage 2: Sprint Creation & Activation

Temporal activity that creates an A2A sprint, populates it with pool
tasks organized by dependency level, activates it, and generates a
dispatch report to the ledger.

Integration points:
- A2A pool MCP: pool-manager.ts (createSprint, addTask, activateSprint)
- Dispatch report pattern: scripts/dispatch_versioning_sprint.py
- Idempotent: deterministic sprint/task IDs from pipeline_id

This activity communicates with the A2A MCP server by writing JSON
files directly to the a2a-data directory (same mechanism as the
MCP server's JsonStore).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from temporalio import activity

from .pipeline_config import HardenedPipelineConfig, get_default_config
from .pipeline_types import PipelinePlan, SprintManifest, TaskDefinition
from .unified_job_protocol import JobSource, JobStatus, UnifiedJob, map_numeric_priority

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# SPRINT CREATION ACTIVITY
# ════════════════════════════════════════════════════════════


@activity.defn
async def create_and_activate_sprint(
    plan_dict: dict[str, Any],
    config_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create sprint in A2A pool, add all tasks, activate.

    Idempotent: if a sprint with the same pipeline_id already exists,
    resumes from where it left off.

    Args:
        plan_dict: Serialized PipelinePlan from Stage 1.
        config_dict: Optional serialized HardenedPipelineConfig.

    Returns:
        Serialized SprintManifest.
    """
    plan = _plan_from_dict(plan_dict)
    config = _config_from_dict(config_dict)
    manifest = _create_sprint(plan, config)
    return asdict(manifest)


def _create_sprint(
    plan: PipelinePlan,
    config: HardenedPipelineConfig,
) -> SprintManifest:
    """Core sprint creation logic (non-activity, testable)."""
    a2a_data = Path(config.a2a_data_dir)
    sprints_dir = a2a_data / "sprints"
    pool_tasks_dir = a2a_data / "pool-tasks"

    # Ensure directories exist
    sprints_dir.mkdir(parents=True, exist_ok=True)
    pool_tasks_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic IDs
    sprint_id = f"spr-{plan.pipeline_id[4:]}"  # Strip "hep-" prefix
    now = datetime.now().isoformat()

    # ── Check for existing sprint (idempotent) ────────────
    sprint_file = sprints_dir / f"{sprint_id}.json"
    if sprint_file.exists():
        existing = json.loads(sprint_file.read_text(encoding="utf-8"))
        if existing.get("status") == "active":
            logger.info(f"Sprint {sprint_id} already active, skipping creation")
            return _manifest_from_existing(existing, plan, config)
        elif existing.get("status") == "planning":
            logger.info(f"Sprint {sprint_id} in planning, resuming...")
        else:
            logger.warning(
                f"Sprint {sprint_id} in unexpected state: {existing.get('status')}"
            )

    # ── Create Sprint ─────────────────────────────────────
    task_id_map: dict[str, str] = {}
    pool_task_ids: list[str] = []

    for task in plan.tasks:
        pool_id = _task_pool_id(plan.pipeline_id, task.task_num)
        task_id_map[task.task_num] = pool_id
        pool_task_ids.append(pool_id)

    sprint_data = {
        "id": sprint_id,
        "name": plan.pipeline_name,
        "description": f"Hardened Pipeline: {plan.pipeline_name} ({plan.total_tasks} tasks)",
        "status": "planning",
        "createdBy": "hardened-pipeline",
        "createdAt": now,
        "updatedAt": now,
        "branch": plan.branch_name,
        "taskIds": pool_task_ids,
        "doneCriteria": plan.done_criteria,
        "metadata": {
            "pipeline_id": plan.pipeline_id,
            "total_tasks": plan.total_tasks,
            "max_parallelism": plan.max_parallelism,
            "estimated_hours": plan.estimated_duration_hours,
        },
    }

    sprint_file.write_text(
        json.dumps(sprint_data, indent=2), encoding="utf-8"
    )
    logger.info(f"Created sprint: {sprint_id} with {len(pool_task_ids)} tasks")

    # ── Create Pool Tasks ─────────────────────────────────
    for task in plan.tasks:
        pool_id = task_id_map[task.task_num]
        pool_task_file = pool_tasks_dir / f"{pool_id}.json"

        if pool_task_file.exists():
            logger.debug(f"Pool task {pool_id} already exists, skipping")
            continue

        # Map depends_on task_nums to pool_task_ids
        pool_depends = [
            task_id_map[dep]
            for dep in task.depends_on
            if dep in task_id_map
        ]

        # Determine initial status
        status = "blocked" if pool_depends else "ready"
        blocked_reason = (
            f"Waiting for: {', '.join(task.depends_on)}"
            if pool_depends else None
        )

        unified_job = UnifiedJob(
            id=pool_id,
            sprint_id=sprint_id,
            title=f"{task.task_num}: {task.title}",
            description=task.description,
            priority=map_numeric_priority(task.priority),
            status=JobStatus.BLOCKED if pool_depends else JobStatus.READY,
            preferred_domain=task.category,
            estimated_complexity=task.complexity,  # type: ignore[arg-type]
            required_skills=list(task.tags),
            dependencies=pool_depends,
            blocked_reason=blocked_reason,
            metadata={
                "task_num": task.task_num,
                "category": task.category,
                "level": task.level,
                "suggested_agent": task.suggested_agent,
                "pipeline_id": plan.pipeline_id,
            },
        )
        source = JobSource(
            system="pipeline_plan",
            ref=f"{plan.pipeline_id}:{task.task_num}",
        )
        pool_task_data = unified_job.to_a2a_task_record(
            source,
            input_text=_build_task_input(task, plan),
            file_scope=task.file_scope,
            tags=task.tags,
            suggested_agent=task.suggested_agent,
            created_by="hardened-pipeline",
        )
        pool_task_data["status"] = status
        pool_task_data["priority"] = task.priority
        pool_task_data["createdAt"] = now
        pool_task_data["updatedAt"] = now

        pool_task_file.write_text(
            json.dumps(pool_task_data, indent=2), encoding="utf-8"
        )

    logger.info(f"Created {len(pool_task_ids)} pool tasks")

    # ── Activate Sprint ───────────────────────────────────
    sprint_data["status"] = "active"
    sprint_data["activatedAt"] = datetime.now().isoformat()
    sprint_data["updatedAt"] = datetime.now().isoformat()
    sprint_file.write_text(
        json.dumps(sprint_data, indent=2), encoding="utf-8"
    )
    logger.info(f"Activated sprint: {sprint_id}")

    # ── Generate Dispatch Report ──────────────────────────
    report_path = _generate_dispatch_report(plan, sprint_id, task_id_map, config)

    # ── Build tasks_by_level ──────────────────────────────
    tasks_by_level: dict[int, list[str]] = {}
    for level, task_nums in plan.levels.items():
        tasks_by_level[level] = [task_id_map[tn] for tn in task_nums]

    return SprintManifest(
        pipeline_id=plan.pipeline_id,
        sprint_id=sprint_id,
        task_id_map=task_id_map,
        pool_task_ids=pool_task_ids,
        tasks_by_level=tasks_by_level,
        dispatch_report_path=str(report_path),
        activated_at=sprint_data["activatedAt"],
        branch_name=plan.branch_name,
    )


# ════════════════════════════════════════════════════════════
# DISPATCH REPORT GENERATOR
# ════════════════════════════════════════════════════════════


def _generate_dispatch_report(
    plan: PipelinePlan,
    sprint_id: str,
    task_id_map: dict[str, str],
    config: HardenedPipelineConfig,
) -> Path:
    """Generate markdown dispatch report to ledger."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    ledger_dir = Path(config.ledger_output_dir)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    report_path = ledger_dir / f"{sprint_id}_DISPATCH.md"

    # Build task table
    table_rows = []
    for task in plan.tasks:
        pool_id = task_id_map[task.task_num]
        deps = ", ".join(task.depends_on) if task.depends_on else "-"
        agent = task.suggested_agent or "(matcher)"
        table_rows.append(
            f"| {task.task_num} | `{pool_id}` | {task.title[:50]} | "
            f"{task.level} | {deps[:30]} | {agent} | {task.complexity} |"
        )

    # Build level summary
    level_summary = []
    for level in sorted(plan.levels.keys()):
        task_nums = plan.levels[level]
        status = "Ready now" if level == 0 else f"After Level {level - 1}"
        level_summary.append(
            f"- **Level {level}** ({status}): {len(task_nums)} tasks "
            f"({', '.join(task_nums[:5])}{'...' if len(task_nums) > 5 else ''})"
        )

    report = f"""# Sprint Dispatched: {plan.pipeline_name}

**Date**: {now}
**Pipeline ID**: `{plan.pipeline_id}`
**Sprint ID**: `{sprint_id}`
**Status**: ACTIVATED FOR A2A POOL
**Authority**: hardened-pipeline
**Next Step**: Matcher daemon auto-claims tasks

---

## Summary

{plan.total_tasks} tasks dispatched across {len(plan.levels)} dependency levels.
Maximum parallelism: {plan.max_parallelism} tasks.
Estimated duration: {plan.estimated_duration_hours:.1f} hours.

---

## Task Mapping

| Task # | Pool ID | Title | Level | Dependencies | Agent | Complexity |
|--------|---------|-------|-------|--------------|-------|------------|
{chr(10).join(table_rows)}

---

## Parallelism Summary

{chr(10).join(level_summary)}

---

## Done Criteria

{chr(10).join(f'- [ ] {c}' for c in plan.done_criteria)}

---

## Sprint Data

- Sprint JSON: `{config.a2a_data_dir}/sprints/{sprint_id}.json`
- Pool tasks: `{config.a2a_data_dir}/pool-tasks/pt-*.json`
- Pipeline ID: `{plan.pipeline_id}`
"""

    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Dispatch report written: {report_path}")
    return report_path


# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════


def _task_pool_id(pipeline_id: str, task_num: str) -> str:
    """Deterministic pool task ID from pipeline + task number."""
    seed = f"{pipeline_id}:{task_num}"
    h = hashlib.sha256(seed.encode()).hexdigest()[:8]
    return f"pt-{h}"


def _build_task_input(task: TaskDefinition, plan: PipelinePlan) -> str:
    """Build the input context string for an agent executing this task."""
    return f"""## Hardened Pipeline Task

**Pipeline**: {plan.pipeline_name} ({plan.pipeline_id})
**Task**: {task.task_num} - {task.title}
**Category**: {task.category}
**Complexity**: {task.complexity}
**Priority**: {task.priority}

## Description

{task.description}

## File Scope

{chr(10).join(f'- {f}' for f in task.file_scope) if task.file_scope else '- (no specific files declared)'}

## Execution Instructions

1. Read the task description and acceptance criteria above
2. Implement the changes within the declared file scope
3. Write tests for any new functionality
4. Report completion with a summary of changes made
"""


def _manifest_from_existing(
    existing: dict[str, Any],
    plan: PipelinePlan,
    config: HardenedPipelineConfig,
) -> SprintManifest:
    """Build SprintManifest from an existing sprint JSON."""
    task_id_map: dict[str, str] = {}
    for task in plan.tasks:
        task_id_map[task.task_num] = _task_pool_id(plan.pipeline_id, task.task_num)

    tasks_by_level: dict[int, list[str]] = {}
    for level, task_nums in plan.levels.items():
        tasks_by_level[level] = [task_id_map[tn] for tn in task_nums]

    report_path = Path(config.ledger_output_dir) / f"{existing['id']}_DISPATCH.md"

    return SprintManifest(
        pipeline_id=plan.pipeline_id,
        sprint_id=existing["id"],
        task_id_map=task_id_map,
        pool_task_ids=existing.get("taskIds", []),
        tasks_by_level=tasks_by_level,
        dispatch_report_path=str(report_path),
        activated_at=existing.get("activatedAt", ""),
        branch_name=existing.get("branch", plan.branch_name),
    )


def _plan_from_dict(d: dict[str, Any]) -> PipelinePlan:
    """Reconstruct PipelinePlan from serialized dict."""
    tasks = [TaskDefinition(**t) for t in d.get("tasks", [])]
    # Convert string keys back to int for levels
    levels = {int(k): v for k, v in d.get("levels", {}).items()}
    return PipelinePlan(
        pipeline_id=d["pipeline_id"],
        pipeline_name=d["pipeline_name"],
        tasks=tasks,
        levels=levels,
        branch_name=d["branch_name"],
        done_criteria=d.get("done_criteria", []),
        agents_required=d.get("agents_required", []),
        total_tasks=d.get("total_tasks", len(tasks)),
        max_parallelism=d.get("max_parallelism", 0),
        estimated_duration_hours=d.get("estimated_duration_hours", 0.0),
        extracted_at=d.get("extracted_at", ""),
    )


def _config_from_dict(d: dict[str, Any] | None) -> HardenedPipelineConfig:
    """Reconstruct config from dict or return defaults."""
    if not d:
        return get_default_config()
    return HardenedPipelineConfig(**d)
