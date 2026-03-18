"""
Hardened Pipeline -- Stage 1: Plan Extraction

Temporal activity that parses an approved buildplan into a structured
PipelinePlan with typed task definitions, dependency level calculation,
and circular dependency detection.

Supported formats:
- tasks_md:  Markdown with ## Task headers and metadata blocks
- json:      Direct JSON array of task objects
- pdr:       (Future) Product Design Review extraction

Integration points:
- Reuses DFS dependency grouping from a2a_sprint_workflow.py
- Follows task structure from scripts/dispatch_versioning_sprint.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from temporalio import activity

from .pipeline_types import (
    COMPLEXITY_HOURS,
    PipelineInput,
    PipelinePlan,
    TaskDefinition,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# PLAN EXTRACTION ACTIVITY
# ════════════════════════════════════════════════════════════


@activity.defn
async def extract_pipeline_plan(pipeline_input: PipelineInput) -> dict[str, Any]:
    """Parse a buildplan file into a PipelinePlan.

    This is a Temporal activity. Returns dict for serialization
    (Temporal requires JSON-serializable return types).

    Raises:
        ValueError: On parse failures, circular deps, empty plans.
        FileNotFoundError: If buildplan_path doesn't exist.
    """
    plan = _extract_plan(pipeline_input)
    return asdict(plan)


def _extract_plan(pipeline_input: PipelineInput) -> PipelinePlan:
    """Core extraction logic (non-activity, testable)."""
    path = Path(pipeline_input.buildplan_path)
    if not path.exists():
        raise FileNotFoundError(f"Buildplan not found: {path}")

    content = path.read_text(encoding="utf-8")
    if not content.strip():
        raise ValueError(f"Empty buildplan: {path}")

    # Parse based on format
    if pipeline_input.buildplan_format == "json":
        tasks = _parse_json_plan(content, path)
    elif pipeline_input.buildplan_format == "tasks_md":
        tasks = _parse_markdown_plan(content, path)
    elif pipeline_input.buildplan_format == "pdr":
        raise ValueError("PDR format not yet supported (Phase 2)")
    else:
        raise ValueError(
            f"Unknown buildplan format: {pipeline_input.buildplan_format}"
        )

    if not tasks:
        raise ValueError(f"Zero tasks extracted from: {path}")

    # Validate required fields
    for task in tasks:
        if not task.title:
            raise ValueError(f"Task {task.task_num} missing title")
        if not task.description:
            raise ValueError(f"Task {task.task_num} missing description")

    # Calculate dependency levels
    levels = _compute_dependency_levels(tasks)

    # Check for circular dependencies (fail-closed)
    _detect_circular_dependencies(tasks)

    # Generate pipeline ID
    pipeline_id = _generate_pipeline_id(pipeline_input.pipeline_name)

    # Branch name
    branch = pipeline_input.branch_name or _generate_branch_name(
        pipeline_input.pipeline_name
    )

    # Collect unique agents
    agents_required = sorted(
        {t.suggested_agent for t in tasks if t.suggested_agent}
    )

    # Estimate duration
    estimated_hours = sum(
        COMPLEXITY_HOURS.get(t.complexity, 3.0) for t in tasks
    )

    # Max parallelism = largest level
    max_parallelism = max(len(nums) for nums in levels.values()) if levels else 0

    # Done criteria
    done_criteria = [
        f"All {len(tasks)} tasks marked as complete",
        "Tests passing for all implemented components",
        "Quality review passed for each task",
        "Sprint summary posted to ledger",
    ]

    return PipelinePlan(
        pipeline_id=pipeline_id,
        pipeline_name=pipeline_input.pipeline_name,
        tasks=tasks,
        levels=levels,
        branch_name=branch,
        done_criteria=done_criteria,
        agents_required=agents_required,
        total_tasks=len(tasks),
        max_parallelism=max_parallelism,
        estimated_duration_hours=estimated_hours,
        extracted_at=datetime.now().isoformat(),
    )


# ════════════════════════════════════════════════════════════
# FORMAT PARSERS
# ════════════════════════════════════════════════════════════


def _parse_json_plan(content: str, path: Path) -> list[TaskDefinition]:
    """Parse JSON buildplan (array of task objects).

    Expected format matches scripts/dispatch_versioning_sprint.py TASKS array:
    [
        {
            "task_num": "VERS-001",
            "title": "Create pyproject.toml",
            "description": "...",
            "level": 0,
            "depends_on": [],
            "file_scope": ["pyproject.toml"],
            "agent": "ops-cicd-architect",
            "priority": 1,
            "complexity": "small",
            "tags": ["python", "packaging"],
            "category": "devops"
        }
    ]
    """
    try:
        raw = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in {path} at line {e.lineno}: {e.msg}"
        ) from e

    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array, got {type(raw).__name__} in {path}")

    tasks: list[TaskDefinition] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Task {i} is not an object in {path}")

        tasks.append(TaskDefinition(
            task_num=str(item.get("task_num", f"TASK-{i+1:03d}")),
            title=str(item.get("title", "")),
            description=str(item.get("description", "")),
            level=int(item.get("level", 0)),
            depends_on=list(item.get("depends_on", [])),
            file_scope=list(item.get("file_scope", [])),
            suggested_agent=item.get("agent") or item.get("suggested_agent"),
            priority=int(item.get("priority", 5)),
            complexity=item.get("complexity", "medium"),
            tags=list(item.get("tags", [])),
            category=item.get("category", "feature"),
        ))

    return tasks


def _parse_markdown_plan(content: str, path: Path) -> list[TaskDefinition]:
    """Parse markdown buildplan (spec-tasks output format).

    Expected format:
    ## Task 1: Title
    **Description**: ...
    **Level**: 0
    **Depends On**: TASK-002, TASK-003
    **File Scope**: file1.py, file2.py
    **Agent**: spec-impl
    **Priority**: 1
    **Complexity**: medium
    **Tags**: python, testing
    **Category**: feature

    Also supports ### headers and - bullet metadata.
    """
    tasks: list[TaskDefinition] = []
    # Split on ## or ### Task headers
    task_blocks = re.split(r"(?m)^#{2,3}\s+(?:Task\s+)?", content)

    for block in task_blocks[1:]:  # Skip preamble before first header
        task = _parse_markdown_task_block(block, len(tasks) + 1)
        if task:
            tasks.append(task)

    # If no ## Task headers, try numbered list format
    if not tasks:
        tasks = _parse_numbered_list_plan(content)

    return tasks


def _parse_markdown_task_block(block: str, index: int) -> TaskDefinition | None:
    """Parse a single markdown task block."""
    lines = block.strip().split("\n")
    if not lines:
        return None

    # First line is the task title (after the ## header was split)
    header = lines[0].strip()
    # Extract task num from patterns like "1: Title" or "VERS-001: Title"
    title_match = re.match(
        r"(?:(\w[\w-]*\d+)[\s:.\-]+)?(.+)", header
    )
    if not title_match:
        return None

    task_num = title_match.group(1) or f"TASK-{index:03d}"
    title = title_match.group(2).strip().rstrip(":")

    # Parse metadata from remaining lines
    body = "\n".join(lines[1:])
    description = _extract_field(body, "Description", body[:500])
    level = int(_extract_field(body, "Level", "0"))
    depends_on = _extract_list_field(body, "Depends On")
    file_scope = _extract_list_field(body, "File Scope")
    agent = _extract_field(body, "Agent", "") or None
    priority = int(_extract_field(body, "Priority", "5"))
    complexity = _extract_field(body, "Complexity", "medium")
    tags = _extract_list_field(body, "Tags")
    category = _extract_field(body, "Category", "feature")

    return TaskDefinition(
        task_num=task_num,
        title=title,
        description=description,
        level=level,
        depends_on=depends_on,
        file_scope=file_scope,
        suggested_agent=agent,
        priority=priority,
        complexity=complexity,
        tags=tags,
        category=category,
    )


def _parse_numbered_list_plan(content: str) -> list[TaskDefinition]:
    """Fallback: parse numbered list format (1. Title\\n   Description)."""
    tasks: list[TaskDefinition] = []
    items = re.findall(
        r"(?m)^\d+\.\s+\*\*(.+?)\*\*\s*(?:\n([\s\S]*?))?(?=\n\d+\.|$)",
        content,
    )
    for i, (title, body) in enumerate(items):
        tasks.append(TaskDefinition(
            task_num=f"TASK-{i+1:03d}",
            title=title.strip(),
            description=body.strip() if body else title.strip(),
            level=0,  # Will be recalculated
        ))
    return tasks


# ════════════════════════════════════════════════════════════
# DEPENDENCY ANALYSIS
# ════════════════════════════════════════════════════════════


def _compute_dependency_levels(tasks: list[TaskDefinition]) -> dict[int, list[str]]:
    """Group tasks by dependency level using topological sort.

    Level 0: No dependencies
    Level N: All dependencies are at levels < N

    This reuses the algorithm from a2a_sprint_workflow.py
    _group_by_dependency_level().
    """
    task_map = {t.task_num: t for t in tasks}
    levels: dict[int, list[str]] = defaultdict(list)
    resolved: dict[str, int] = {}

    # Tasks with no dependencies are Level 0
    for task in tasks:
        if not task.depends_on:
            resolved[task.task_num] = 0
            levels[0].append(task.task_num)

    # Iteratively resolve remaining tasks
    max_iterations = len(tasks) + 1
    for _ in range(max_iterations):
        progress = False
        for task in tasks:
            if task.task_num in resolved:
                continue

            # Check if all dependencies are resolved
            dep_levels = []
            all_resolved = True
            for dep in task.depends_on:
                if dep in resolved:
                    dep_levels.append(resolved[dep])
                else:
                    all_resolved = False
                    break

            if all_resolved and dep_levels:
                level = max(dep_levels) + 1
                resolved[task.task_num] = level
                levels[level].append(task.task_num)
                task.level = level  # Update task's level
                progress = True

        if not progress:
            break

    # Any unresolved tasks have broken or circular dependencies
    unresolved = [t.task_num for t in tasks if t.task_num not in resolved]
    if unresolved:
        logger.warning(
            f"Tasks with unresolvable dependencies: {unresolved}. "
            "Placing at max_level + 1."
        )
        max_level = max(levels.keys()) if levels else 0
        for tn in unresolved:
            levels[max_level + 1].append(tn)
            task_map[tn].level = max_level + 1

    return dict(levels)


def _detect_circular_dependencies(tasks: list[TaskDefinition]) -> None:
    """Detect circular dependencies using DFS. Raises ValueError if found."""
    task_nums = {t.task_num for t in tasks}
    dep_map = {t.task_num: t.depends_on for t in tasks}

    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {tn: WHITE for tn in task_nums}
    path: list[str] = []

    def dfs(node: str) -> list[str] | None:
        color[node] = GRAY
        path.append(node)

        for dep in dep_map.get(node, []):
            if dep not in task_nums:
                continue  # Skip external dependencies
            if color[dep] == GRAY:
                # Found cycle -- extract it
                cycle_start = path.index(dep)
                cycle = path[cycle_start:] + [dep]
                return cycle
            if color[dep] == WHITE:
                result = dfs(dep)
                if result:
                    return result

        path.pop()
        color[node] = BLACK
        return None

    for task_num in task_nums:
        if color[task_num] == WHITE:
            cycle = dfs(task_num)
            if cycle:
                cycle_str = " -> ".join(cycle)
                raise ValueError(
                    f"Circular dependency detected: {cycle_str}"
                )


# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════


def _extract_field(text: str, field_name: str, default: str = "") -> str:
    """Extract a **Field**: value or - **Field**: value from markdown.

    Uses [ \\t]* (not \\s*) after the colon to avoid matching across newlines
    when the field value is empty.
    """
    patterns = [
        rf"\*\*{field_name}\*\*[ \t]*:[ \t]*(.+?)(?:\n|$)",
        rf"-[ \t]*\*\*{field_name}\*\*[ \t]*:[ \t]*(.+?)(?:\n|$)",
        rf"{field_name}[ \t]*:[ \t]*(.+?)(?:\n|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return default


def _extract_list_field(text: str, field_name: str) -> list[str]:
    """Extract a comma-separated list field from markdown."""
    raw = _extract_field(text, field_name, "")
    if not raw or raw == "-" or raw.lower() == "none":
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _generate_pipeline_id(name: str) -> str:
    """Generate deterministic pipeline ID from name + timestamp."""
    seed = f"{name}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    h = hashlib.sha256(seed.encode()).hexdigest()[:8]
    return f"hep-{h}"


def _generate_branch_name(name: str) -> str:
    """Generate git branch name from pipeline name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"sprint/{slug}"
