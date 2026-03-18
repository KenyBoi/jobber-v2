"""A2A Sprint Pool Workflow - Temporal Implementation

This workflow replaces the JSON-based A2A sprint pool with Temporal's durable execution.

Key Features:
- Tasks are child workflows (AgentExecutionWorkflow)
- Dependency resolution via level-based execution
- File-scope conflict detection at workflow level
- State persistence in workflow variables (no JSON I/O)
- Automatic retry and fault tolerance
- Full observability via Temporal UI and Langfuse

Architecture:
    Sprint (Parent Workflow)
      ├─ Task-A (Child Workflow) - Level 0
      ├─ Task-B (Child Workflow) - Level 0
      ├─ Task-C (Child Workflow) - Level 1 (depends on Task-A)
      └─ Task-D (Child Workflow) - Level 2 (depends on Task-C)

See A2A_TEMPORAL_DESIGN.md for full architecture documentation.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Set, Optional, Any
from dataclasses import dataclass, field
from enum import Enum

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ChildWorkflowError

with workflow.unsafe.imports_passed_through():
    from .shared_agents import (
        AgentExecutionConfig,
        AgentExecutionResult,
        AgentExecutionStatus,
        AGENT_TASK_QUEUE,
    )
    # Import child workflow and activities to bypass sandbox restrictions
    from .agent_execution_workflow import AgentExecutionWorkflow
    from .a2a_sprint_activities import export_sprint_to_json_activity


# ════════════════════════════════════════════════════════════════
# DATA MODELS
# ════════════════════════════════════════════════════════════════

class SprintStatus(str, Enum):
    """Sprint lifecycle status"""
    PLANNING = "planning"      # Tasks being added, not yet started
    ACTIVE = "active"          # Agents can claim and execute tasks
    PAUSED = "paused"          # No new claims allowed, existing tasks continue
    COMPLETED = "completed"    # All tasks done
    ABORTED = "aborted"        # Sprint cancelled


class TaskStatus(str, Enum):
    """Task lifecycle status within sprint"""
    BLOCKED = "blocked"        # Dependencies not met
    READY = "ready"            # Claimable by agents
    CLAIMED = "claimed"        # Agent has claimed, not yet started
    WORKING = "working"        # Agent actively executing
    COMPLETED = "completed"    # Task finished successfully
    FAILED = "failed"          # Task failed after retries
    CANCELLED = "cancelled"    # Task removed from sprint


@dataclass
class TaskState:
    """State of a single task within the sprint workflow"""
    id: str
    title: str
    description: str
    config: AgentExecutionConfig
    status: TaskStatus
    level: int                                 # Dependency level (0 = no deps)
    depends_on: List[str] = field(default_factory=list)
    file_scope: List[str] = field(default_factory=list)
    claimed_by: Optional[str] = None
    claimed_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    output: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    retry_count: int = 0


@dataclass
class A2ASprintConfig:
    """Configuration for A2A sprint execution"""
    sprint_id: str
    name: str
    description: str
    tasks: List[AgentExecutionConfig]
    max_concurrent_tasks: int = 10
    timeout_hours: int = 48
    export_to_json: bool = False               # Export final state to JSON for compatibility
    langfuse_parent_trace_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class A2ASprintResult:
    """Result of sprint execution"""
    sprint_id: str
    name: str
    status: str  # Sprint status as string (e.g., "completed", "failed")
    tasks_completed: int
    tasks_failed: int
    tasks_cancelled: int
    task_results: List[Dict[str, Any]]
    created_at: str
    activated_at: Optional[str]
    completed_at: Optional[str]
    duration_seconds: float
    error_message: Optional[str] = None


# ════════════════════════════════════════════════════════════════
# WORKFLOW DEFINITION
# ════════════════════════════════════════════════════════════════

@workflow.defn
class A2ASprintWorkflow:
    """
    Temporal workflow for A2A sprint pool execution.

    This workflow orchestrates parallel agent execution with:
    - Dependency resolution (level-based execution)
    - File-scope conflict detection
    - Automatic retry and fault tolerance
    - Progress tracking via Langfuse
    - State persistence in workflow variables

    Lifecycle:
        1. PLANNING: Tasks are added, workflow waits for activation
        2. ACTIVE: Tasks execute level-by-level with dependency resolution
        3. COMPLETED: All tasks done, final state exported

    Signals:
        - activate(): Transition from PLANNING to ACTIVE
        - pause(): Pause sprint (no new claims)
        - resume(): Resume sprint execution
        - abort(): Cancel sprint and all tasks
        - claim_task(task_id, agent_name): Agent claims a task
        - task_completed(task_id, result): Child workflow reports completion
        - task_failed(task_id, error): Child workflow reports failure

    Queries:
        - get_status(): Current sprint status and progress
        - list_claimable_tasks(): Tasks ready for claiming
        - get_task_status(task_id): Status of specific task
    """

    def __init__(self):
        """Initialize workflow state (all state is durable)"""
        # Sprint metadata
        self.sprint_id: str = ""
        self.sprint_name: str = ""
        self.sprint_description: str = ""
        self.status: SprintStatus = SprintStatus.PLANNING

        # Task state
        self.tasks: Dict[str, TaskState] = {}                  # task_id → TaskState
        self.completed_task_ids: Set[str] = set()
        self.failed_task_ids: Set[str] = set()
        self.cancelled_task_ids: Set[str] = set()

        # File scope tracking (for conflict detection)
        self.active_file_scopes: Dict[str, str] = {}          # normalized_path → task_id

        # Child workflow handles
        self.active_workflows: Dict[str, workflow.ChildWorkflowHandle] = {}

        # Configuration
        self.max_concurrent_tasks: int = 10
        self.timeout_hours: int = 48
        self.export_to_json: bool = False

        # Timestamps
        self.created_at: str = ""
        self.activated_at: Optional[str] = None
        self.completed_at: Optional[str] = None

        # Observability
        self.langfuse_parent_trace_id: Optional[str] = None

    # ════════════════════════════════════════════════════════════
    # WORKFLOW RUN METHOD
    # ════════════════════════════════════════════════════════════

    @workflow.run
    async def run(self, config: A2ASprintConfig) -> A2ASprintResult:
        """
        Execute A2A sprint with dependency-aware task scheduling.

        Flow:
            1. Initialize sprint state from config
            2. Build dependency graph, group tasks by level
            3. Wait for activation signal (or timeout)
            4. Execute tasks level-by-level:
               - Start child workflows for tasks with no file conflicts
               - Wait for level completion before moving to next level
            5. Mark sprint complete, export final state

        Args:
            config: Sprint configuration with tasks and settings

        Returns:
            Sprint result with task outcomes and metrics
        """
        # Initialize state
        self.sprint_id = config.sprint_id
        self.sprint_name = config.name
        self.sprint_description = config.description
        self.status = SprintStatus.PLANNING
        self.max_concurrent_tasks = config.max_concurrent_tasks
        self.timeout_hours = config.timeout_hours
        self.export_to_json = config.export_to_json
        self.langfuse_parent_trace_id = config.langfuse_parent_trace_id
        self.created_at = workflow.now().isoformat()

        workflow.logger.info(
            f"[{self.sprint_id}] Sprint created: {self.sprint_name} "
            f"({len(config.tasks)} tasks)"
        )

        # Initialize tasks
        self._initialize_tasks(config.tasks)

        # Build dependency graph
        levels = self._group_by_dependency_level()
        workflow.logger.info(
            f"[{self.sprint_id}] Dependency graph built: {len(levels)} levels"
        )

        # Wait for activation signal (or timeout after 24 hours)
        try:
            await workflow.wait_condition(
                lambda: self.status != SprintStatus.PLANNING,
                timeout=timedelta(hours=24)
            )
        except TimeoutError:
            workflow.logger.error(
                f"[{self.sprint_id}] Sprint activation timeout after 24 hours"
            )
            self.status = SprintStatus.ABORTED
            return self._build_sprint_result()

        if self.status == SprintStatus.ABORTED:
            workflow.logger.info(f"[{self.sprint_id}] Sprint aborted before activation")
            return self._build_sprint_result()

        # Sprint is now active
        self.activated_at = workflow.now().isoformat()
        workflow.logger.info(f"[{self.sprint_id}] Sprint activated")

        # Execute tasks level by level
        await self._execute_all_levels(levels)

        # Mark complete
        self.status = SprintStatus.COMPLETED
        self.completed_at = workflow.now().isoformat()

        workflow.logger.info(
            f"[{self.sprint_id}] Sprint completed: "
            f"{len(self.completed_task_ids)} completed, "
            f"{len(self.failed_task_ids)} failed, "
            f"{len(self.cancelled_task_ids)} cancelled"
        )

        # Optional: Export to JSON for backward compatibility
        if self.export_to_json:
            await self._export_to_json()

        return self._build_sprint_result()

    # ════════════════════════════════════════════════════════════
    # SIGNALS (EXTERNAL EVENTS)
    # ════════════════════════════════════════════════════════════

    @workflow.signal
    async def activate(self):
        """Activate sprint, transition from PLANNING to ACTIVE"""
        if self.status != SprintStatus.PLANNING:
            workflow.logger.warning(
                f"[{self.sprint_id}] Cannot activate sprint in state {self.status.value}"
            )
            return

        self.status = SprintStatus.ACTIVE
        workflow.logger.info(f"[{self.sprint_id}] Sprint activated")

    @workflow.signal
    async def pause(self):
        """Pause sprint, no new claims allowed"""
        if self.status != SprintStatus.ACTIVE:
            workflow.logger.warning(
                f"[{self.sprint_id}] Cannot pause sprint in state {self.status.value}"
            )
            return

        self.status = SprintStatus.PAUSED
        workflow.logger.info(f"[{self.sprint_id}] Sprint paused")

    @workflow.signal
    async def resume(self):
        """Resume paused sprint"""
        if self.status != SprintStatus.PAUSED:
            workflow.logger.warning(
                f"[{self.sprint_id}] Cannot resume sprint in state {self.status.value}"
            )
            return

        self.status = SprintStatus.ACTIVE
        workflow.logger.info(f"[{self.sprint_id}] Sprint resumed")

    @workflow.signal
    async def abort(self):
        """Cancel sprint and all active tasks"""
        if self.status in {SprintStatus.COMPLETED, SprintStatus.ABORTED}:
            workflow.logger.warning(
                f"[{self.sprint_id}] Cannot abort sprint in terminal state {self.status.value}"
            )
            return

        self.status = SprintStatus.ABORTED

        # Cancel all non-terminal tasks
        for task in self.tasks.values():
            if task.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                task.status = TaskStatus.CANCELLED
                task.completed_at = workflow.now().isoformat()
                self.cancelled_task_ids.add(task.id)

                # Release file scopes
                self._release_file_scopes(task.id)

        workflow.logger.info(
            f"[{self.sprint_id}] Sprint aborted, {len(self.cancelled_task_ids)} tasks cancelled"
        )

    @workflow.signal
    async def claim_task(self, task_id: str, agent_name: str):
        """
        Agent claims a task, starts child workflow.

        This signal is sent by the A2A MCP server when an agent
        calls a2a_pool_claim(sprint_id, task_id, agent_name).

        Flow:
            1. Validate task is claimable (status=ready, no file conflicts)
            2. Transition task to claimed
            3. Start child workflow (AgentExecutionWorkflow)
            4. Store child workflow handle for monitoring

        Args:
            task_id: Task to claim
            agent_name: Agent claiming the task
        """
        # TODO: Implement in Task 5.2
        pass

    @workflow.signal
    async def task_completed(self, task_id: str, result: Dict[str, Any]):
        """
        Child workflow reports task completion.

        Flow:
            1. Mark task as completed
            2. Add to completed_task_ids set
            3. Release file scopes
            4. Resolve dependencies (promote blocked tasks to ready)
            5. Check if sprint is complete

        Args:
            task_id: Task that completed
            result: Task execution result
        """
        task = self.tasks.get(task_id)
        if not task:
            workflow.logger.error(
                f"[{self.sprint_id}] Cannot complete unknown task: {task_id}"
            )
            return

        # Mark task as completed
        task.status = TaskStatus.COMPLETED
        task.completed_at = workflow.now().isoformat()
        task.output = result

        # Add to completed set
        self.completed_task_ids.add(task_id)

        # Release file scopes
        self._release_file_scopes(task_id)

        # Remove from active workflows
        if task_id in self.active_workflows:
            del self.active_workflows[task_id]

        workflow.logger.info(
            f"[{self.sprint_id}] Task {task_id} completed "
            f"({len(self.completed_task_ids)}/{len(self.tasks)} total)"
        )

        # Resolve dependencies: promote blocked tasks to ready
        self._resolve_dependencies()

        # Check sprint completion
        if self._check_sprint_completion():
            workflow.logger.info(
                f"[{self.sprint_id}] All tasks complete, sprint finishing"
            )

    @workflow.signal
    async def task_failed(self, task_id: str, error: str):
        """
        Child workflow reports task failure.

        Args:
            task_id: Task that failed
            error: Error message
        """
        task = self.tasks.get(task_id)
        if not task:
            workflow.logger.error(
                f"[{self.sprint_id}] Cannot fail unknown task: {task_id}"
            )
            return

        # Mark task as failed
        task.status = TaskStatus.FAILED
        task.completed_at = workflow.now().isoformat()
        task.error_message = error

        # Add to failed set
        self.failed_task_ids.add(task_id)

        # Release file scopes
        self._release_file_scopes(task_id)

        # Remove from active workflows
        if task_id in self.active_workflows:
            del self.active_workflows[task_id]

        workflow.logger.error(
            f"[{self.sprint_id}] Task {task_id} failed: {error} "
            f"({len(self.failed_task_ids)} failed, "
            f"{len(self.completed_task_ids)} completed)"
        )

        # Check sprint completion
        if self._check_sprint_completion():
            workflow.logger.info(
                f"[{self.sprint_id}] All tasks terminal, sprint finishing"
            )

    # ════════════════════════════════════════════════════════════
    # QUERIES (READ-ONLY STATE ACCESS)
    # ════════════════════════════════════════════════════════════

    @workflow.query
    def get_status(self) -> Dict[str, Any]:
        """Get current sprint status and progress"""
        # Count tasks by status
        status_counts = {
            "blocked": 0,
            "ready": 0,
            "claimed": 0,
            "working": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
        }
        for task in self.tasks.values():
            status_counts[task.status.value] += 1

        return {
            "sprint_id": self.sprint_id,
            "name": self.sprint_name,
            "description": self.sprint_description,
            "status": self.status.value,
            "total_tasks": len(self.tasks),
            "tasks_by_status": status_counts,
            "completed_task_ids": list(self.completed_task_ids),
            "failed_task_ids": list(self.failed_task_ids),
            "cancelled_task_ids": list(self.cancelled_task_ids),
            "active_workflows_count": len(self.active_workflows),
            "created_at": self.created_at,
            "activated_at": self.activated_at,
            "completed_at": self.completed_at,
            "progress_percent": (
                int(100 * len(self.completed_task_ids) / len(self.tasks))
                if self.tasks else 0
            ),
        }

    @workflow.query
    def list_claimable_tasks(self) -> List[Dict[str, Any]]:
        """Get tasks that are ready to claim (no file conflicts)"""
        # Only allow claiming if sprint is active
        if self.status != SprintStatus.ACTIVE:
            return []

        claimable_tasks = []
        for task_id, task in self.tasks.items():
            # Task must be in READY state
            if task.status != TaskStatus.READY:
                continue

            # Check file conflicts
            has_conflicts = self._has_file_conflicts(task_id)

            claimable_tasks.append({
                "task_id": task_id,
                "title": task.title,
                "description": task.description,
                "level": task.level,
                "depends_on": task.depends_on,
                "file_scope": task.file_scope,
                "priority": task.config.metadata.get("priority", 0),
                "estimated_complexity": task.config.metadata.get("estimated_complexity"),
                "tags": task.config.metadata.get("tags", []),
                "has_file_conflicts": has_conflicts,
                "is_claimable": not has_conflicts,
            })

        # Sort by priority (descending), then by level (ascending)
        claimable_tasks.sort(
            key=lambda t: (-t["priority"], t["level"])
        )

        return claimable_tasks

    @workflow.query
    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Get status of a specific task"""
        task = self.tasks.get(task_id)
        if not task:
            return None

        return {
            "task_id": task_id,
            "title": task.title,
            "description": task.description,
            "status": task.status.value,
            "level": task.level,
            "depends_on": task.depends_on,
            "file_scope": task.file_scope,
            "claimed_by": task.claimed_by,
            "claimed_at": task.claimed_at,
            "started_at": task.started_at,
            "completed_at": task.completed_at,
            "output": task.output,
            "error_message": task.error_message,
            "retry_count": task.retry_count,
        }

    # ════════════════════════════════════════════════════════════
    # PRIVATE METHODS (IMPLEMENTATION LOGIC)
    # ════════════════════════════════════════════════════════════

    def _initialize_tasks(self, task_configs: List[AgentExecutionConfig]):
        """
        Initialize task state from config.

        Creates TaskState objects from AgentExecutionConfig,
        sets initial status based on dependencies.

        Args:
            task_configs: List of task configurations
        """
        for config in task_configs:
            # Determine initial status based on dependencies
            has_dependencies = bool(config.metadata.get("depends_on", []))
            initial_status = TaskStatus.BLOCKED if has_dependencies else TaskStatus.READY

            # Create TaskState
            task_state = TaskState(
                id=config.task_id,
                title=config.metadata.get("title", config.task_id),
                description=config.metadata.get("description", ""),
                config=config,
                status=initial_status,
                level=0,  # Will be calculated in _group_by_dependency_level
                depends_on=config.metadata.get("depends_on", []),
                file_scope=config.metadata.get("file_scope", []),
            )

            self.tasks[config.task_id] = task_state

            workflow.logger.info(
                f"[{self.sprint_id}] Initialized task {config.task_id}: "
                f"status={initial_status.value}, deps={task_state.depends_on}"
            )

    def _group_by_dependency_level(self) -> Dict[int, List[str]]:
        """
        Group tasks by dependency level for parallel execution.

        Level 0: No dependencies
        Level N: Depends on tasks at level N-1 or lower

        Returns:
            Dict mapping level → list of task_ids
        """
        levels: Dict[int, List[str]] = {}
        task_levels: Dict[str, int] = {}
        visited: Set[str] = set()
        visiting: Set[str] = set()

        def calculate_level(task_id: str) -> int:
            """Calculate dependency level for a task using DFS."""
            # Circular dependency detection
            if task_id in visiting:
                cycle_path = " → ".join(list(visiting) + [task_id])
                raise ValueError(
                    f"Circular dependency detected: {cycle_path}"
                )

            # Already calculated
            if task_id in visited:
                return task_levels[task_id]

            visiting.add(task_id)

            task = self.tasks.get(task_id)
            if not task:
                raise ValueError(f"Task not found: {task_id}")

            # Base case: no dependencies
            if not task.depends_on:
                level = 0
            else:
                # Recursive case: level = max(dependency levels) + 1
                max_dep_level = -1
                for dep_id in task.depends_on:
                    if dep_id not in self.tasks:
                        raise ValueError(
                            f"Task {task_id} depends on non-existent task: {dep_id}"
                        )
                    dep_level = calculate_level(dep_id)
                    max_dep_level = max(max_dep_level, dep_level)
                level = max_dep_level + 1

            # Store result
            task_levels[task_id] = level
            task.level = level
            visited.add(task_id)
            visiting.remove(task_id)

            return level

        # Calculate level for each task
        for task_id in self.tasks.keys():
            level = calculate_level(task_id)

            # Group by level
            if level not in levels:
                levels[level] = []
            levels[level].append(task_id)

        workflow.logger.info(
            f"[{self.sprint_id}] Dependency levels: "
            f"{', '.join(f'L{lvl}={len(tasks)}' for lvl, tasks in sorted(levels.items()))}"
        )

        return levels

    async def _execute_all_levels(self, levels: Dict[int, List[str]]):
        """
        Execute tasks level by level, waiting for each level to complete.

        Within a level, tasks execute in parallel (up to max_concurrent limit).
        File-scope conflicts are checked before starting each task.

        Args:
            levels: Dict mapping level → task_ids
        """
        for level_num in sorted(levels.keys()):
            level_task_ids = levels[level_num]
            workflow.logger.info(
                f"[{self.sprint_id}] Executing level {level_num}: "
                f"{len(level_task_ids)} tasks"
            )

            # Start workflows for all tasks at this level
            started_tasks: List[str] = []
            deferred_tasks: List[str] = []

            for task_id in level_task_ids:
                task = self.tasks[task_id]

                # Skip if task is not ready (dependencies not met)
                if task.status != TaskStatus.READY:
                    workflow.logger.warning(
                        f"[{self.sprint_id}] Task {task_id} not ready "
                        f"(status={task.status.value}), skipping"
                    )
                    continue

                # Check file conflicts before starting
                if self._has_file_conflicts(task_id):
                    workflow.logger.info(
                        f"[{self.sprint_id}] Task {task_id} has file conflicts, "
                        f"deferring to next wave"
                    )
                    deferred_tasks.append(task_id)
                    continue

                # Start child workflow
                success = await self._start_task_workflow(task_id)
                if success:
                    started_tasks.append(task_id)
                else:
                    deferred_tasks.append(task_id)

            workflow.logger.info(
                f"[{self.sprint_id}] Level {level_num}: started {len(started_tasks)} tasks, "
                f"deferred {len(deferred_tasks)} tasks"
            )

            # Wait for all started tasks to complete
            for task_id in started_tasks:
                if task_id in self.active_workflows:
                    child_handle = self.active_workflows[task_id]
                    try:
                        # Wait for child workflow to complete
                        result = await child_handle
                        # Process result via task_completed signal
                        await self.task_completed(task_id, result)
                    except ChildWorkflowError as e:
                        workflow.logger.error(
                            f"[{self.sprint_id}] Task {task_id} failed: {e}"
                        )
                        await self.task_failed(task_id, str(e))
                    except Exception as e:
                        workflow.logger.error(
                            f"[{self.sprint_id}] Unexpected error in task {task_id}: {e}"
                        )
                        await self.task_failed(task_id, str(e))

            # Retry deferred tasks if any became available
            if deferred_tasks:
                workflow.logger.info(
                    f"[{self.sprint_id}] Retrying {len(deferred_tasks)} deferred tasks"
                )
                retry_started = []
                for task_id in deferred_tasks:
                    if not self._has_file_conflicts(task_id):
                        success = await self._start_task_workflow(task_id)
                        if success:
                            retry_started.append(task_id)

                # Wait for retried tasks
                for task_id in retry_started:
                    if task_id in self.active_workflows:
                        child_handle = self.active_workflows[task_id]
                        try:
                            result = await child_handle
                            await self.task_completed(task_id, result)
                        except Exception as e:
                            workflow.logger.error(
                                f"[{self.sprint_id}] Retried task {task_id} failed: {e}"
                            )
                            await self.task_failed(task_id, str(e))

            workflow.logger.info(f"[{self.sprint_id}] Level {level_num} complete")

    async def _start_task_workflow(self, task_id: str) -> bool:
        """
        Start child workflow for a task.

        Checks file conflicts before starting. If conflict detected,
        returns False and task is deferred to next wave.

        Args:
            task_id: Task to start

        Returns:
            True if workflow started, False if deferred due to conflicts
        """
        task = self.tasks.get(task_id)
        if not task:
            workflow.logger.error(f"[{self.sprint_id}] Task not found: {task_id}")
            return False

        # Check file conflicts (double-check, should already be done by caller)
        if self._has_file_conflicts(task_id):
            return False

        # Acquire file scopes
        self._acquire_file_scopes(task_id)

        # Transition task to CLAIMED
        task.status = TaskStatus.CLAIMED
        task.claimed_at = workflow.now().isoformat()

        try:
            # Extract agent_name and parameters from config for child workflow
            # AgentExecutionWorkflow.run() expects (agent_name: str, agent_config: dict)
            agent_name = task.config.agent_name
            agent_config = {
                "task_id": task.config.task_id,
                "instructions": task.config.instructions,
                "parameters": task.config.parameters,
                "file_scope": task.config.file_scope,
                "timeout_minutes": task.config.timeout_minutes,
            }

            # Start child workflow (AgentExecutionWorkflow)
            child_handle = await workflow.start_child_workflow(
                AgentExecutionWorkflow.run,
                args=[agent_name, agent_config],
                id=f"{self.sprint_id}-{task_id}",
                task_queue=AGENT_TASK_QUEUE,
                retry_policy=RetryPolicy(
                    maximum_attempts=3,
                    initial_interval=timedelta(seconds=1),
                    maximum_interval=timedelta(seconds=10),
                    backoff_coefficient=2.0,
                )
            )

            # Store child workflow handle
            self.active_workflows[task_id] = child_handle

            # Transition to WORKING
            task.status = TaskStatus.WORKING
            task.started_at = workflow.now().isoformat()

            workflow.logger.info(
                f"[{self.sprint_id}] Started child workflow for task {task_id}"
            )

            return True

        except Exception as e:
            workflow.logger.error(
                f"[{self.sprint_id}] Failed to start child workflow for {task_id}: {e}"
            )
            # Release file scopes on failure
            self._release_file_scopes(task_id)
            task.status = TaskStatus.READY
            return False

    def _has_file_conflicts(self, task_id: str) -> bool:
        """
        Check if task's file scope conflicts with active tasks.

        A conflict exists if:
        - Any file in task.file_scope is already in active_file_scopes
        - Any file overlaps with active file (e.g., "src/" conflicts with "src/foo.py")

        Args:
            task_id: Task to check

        Returns:
            True if conflicts exist, False otherwise
        """
        task = self.tasks.get(task_id)
        if not task:
            return False

        for file_path in task.file_scope:
            normalized = self._normalize_path(file_path)

            # Check exact match
            if normalized in self.active_file_scopes:
                conflicting_task = self.active_file_scopes[normalized]
                workflow.logger.debug(
                    f"[{self.sprint_id}] File conflict: {normalized} "
                    f"(task {task_id} vs {conflicting_task})"
                )
                return True

            # Check parent/child overlap with all active files
            for active_file, active_task_id in self.active_file_scopes.items():
                if self._paths_overlap(normalized, active_file):
                    workflow.logger.debug(
                        f"[{self.sprint_id}] Path overlap: {normalized} overlaps with "
                        f"{active_file} (task {task_id} vs {active_task_id})"
                    )
                    return True

        return False

    def _acquire_file_scopes(self, task_id: str):
        """
        Acquire file scopes for a task (mark files as in-use).

        Args:
            task_id: Task acquiring scopes
        """
        task = self.tasks.get(task_id)
        if not task:
            return

        for file_path in task.file_scope:
            normalized = self._normalize_path(file_path)
            self.active_file_scopes[normalized] = task_id

        workflow.logger.debug(
            f"[{self.sprint_id}] Acquired file scopes for task {task_id}: "
            f"{task.file_scope}"
        )

    def _release_file_scopes(self, task_id: str):
        """
        Release file scopes when task completes.

        Args:
            task_id: Task releasing scopes
        """
        files_to_remove = [
            file_path for file_path, tid in self.active_file_scopes.items()
            if tid == task_id
        ]

        for file_path in files_to_remove:
            del self.active_file_scopes[file_path]

        if files_to_remove:
            workflow.logger.debug(
                f"[{self.sprint_id}] Released file scopes for task {task_id}: "
                f"{files_to_remove}"
            )

    def _resolve_dependencies(self):
        """
        Promote blocked tasks to ready when dependencies are met.

        Called after a task completes. Scans all blocked tasks,
        checks if dependencies are in completed_task_ids, promotes to ready.
        """
        promoted_count = 0

        for task_id, task in self.tasks.items():
            # Only check blocked tasks
            if task.status != TaskStatus.BLOCKED:
                continue

            # Check if all dependencies are completed
            all_deps_met = all(
                dep_id in self.completed_task_ids
                for dep_id in task.depends_on
            )

            if all_deps_met:
                # Promote to ready
                task.status = TaskStatus.READY
                promoted_count += 1
                workflow.logger.info(
                    f"[{self.sprint_id}] Task {task_id} promoted to READY "
                    f"(dependencies met: {task.depends_on})"
                )

        if promoted_count > 0:
            workflow.logger.info(
                f"[{self.sprint_id}] Promoted {promoted_count} tasks to READY"
            )

    def _check_sprint_completion(self) -> bool:
        """
        Check if sprint is complete (all tasks terminal).

        Returns:
            True if all tasks are completed/failed/cancelled
        """
        terminal_states = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
        terminal_count = sum(
            1 for task in self.tasks.values()
            if task.status in terminal_states
        )

        return terminal_count == len(self.tasks)

    def _build_sprint_result(self) -> A2ASprintResult:
        """
        Build final sprint result for return.

        Returns:
            A2ASprintResult with task outcomes and metrics
        """
        # Calculate duration
        duration_seconds = 0.0
        if self.created_at and self.completed_at:
            created = datetime.fromisoformat(self.created_at)
            completed = datetime.fromisoformat(self.completed_at)
            duration_seconds = (completed - created).total_seconds()

        # Aggregate task results
        task_results = []
        for task_id, task in self.tasks.items():
            task_results.append({
                "task_id": task_id,
                "title": task.title,
                "status": task.status.value,
                "level": task.level,
                "depends_on": task.depends_on,
                "claimed_by": task.claimed_by,
                "started_at": task.started_at,
                "completed_at": task.completed_at,
                "output": task.output,
                "error_message": task.error_message,
                "retry_count": task.retry_count,
            })

        return A2ASprintResult(
            sprint_id=self.sprint_id,
            name=self.sprint_name,
            status=self.status.value,  # Convert enum to string for JSON serialization
            tasks_completed=len(self.completed_task_ids),
            tasks_failed=len(self.failed_task_ids),
            tasks_cancelled=len(self.cancelled_task_ids),
            task_results=task_results,
            created_at=self.created_at,
            activated_at=self.activated_at,
            completed_at=self.completed_at,
            duration_seconds=duration_seconds,
        )

    async def _export_to_json(self):
        """
        Export final sprint state to JSON for backward compatibility.

        This is optional and only runs if export_to_json=True.
        Creates JSON files compatible with the admem-a2a MCP server format:
        - sprints/{sprint_id}.json
        - pool-tasks/{task_id}.json
        """
        try:
            # Build sprint data for export
            sprint_data = {
                "id": self.sprint_id,
                "name": self.sprint_name,
                "description": self.sprint_description,
                "status": self.status.value,
                "taskIds": list(self.tasks.keys()),
                "createdAt": self.created_at,
                "updatedAt": self.completed_at or workflow.now().isoformat(),
                "activatedAt": self.activated_at,
                "completedAt": self.completed_at,
            }

            # Build task data for export
            task_data_list = []
            for task_id, task in self.tasks.items():
                task_data = {
                    "id": task_id,
                    "sprintId": self.sprint_id,
                    "title": task.title,
                    "description": task.description,
                    "status": task.status.value,
                    "dependsOn": task.depends_on,
                    "fileScope": task.file_scope,
                    "claimedBy": task.claimed_by,
                    "claimedAt": task.claimed_at,
                    "startedAt": task.started_at,
                    "completedAt": task.completed_at,
                    "output": task.output,
                    "errorMessage": task.error_message,
                    "retryCount": task.retry_count,
                    "createdAt": self.created_at,
                    "updatedAt": task.completed_at or workflow.now().isoformat(),
                }
                task_data_list.append(task_data)

            # Execute export activity
            await workflow.execute_activity(
                export_sprint_to_json_activity,
                args=[sprint_data, task_data_list],
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=RetryPolicy(
                    maximum_attempts=3,
                    initial_interval=timedelta(seconds=1),
                    maximum_interval=timedelta(seconds=10),
                    backoff_coefficient=2.0,
                )
            )

            workflow.logger.info(
                f"[{self.sprint_id}] Sprint state exported to JSON files"
            )

        except Exception as e:
            workflow.logger.error(
                f"[{self.sprint_id}] Failed to export sprint to JSON: {e}"
            )
            # Don't fail the workflow if export fails (it's optional)
            pass

    @staticmethod
    def _normalize_path(path: str) -> str:
        """
        Normalize file path for cross-platform comparison.

        Converts backslashes to forward slashes, removes trailing slash.

        Args:
            path: Path to normalize

        Returns:
            Normalized path
        """
        return path.replace("\\", "/").rstrip("/")

    @staticmethod
    def _paths_overlap(path_a: str, path_b: str) -> bool:
        """
        Check if two paths overlap (exact match or parent/child).

        Examples:
            - "src/" overlaps with "src/foo.py" (parent)
            - "src/foo.py" overlaps with "src/foo.py" (exact)
            - "src/foo.py" does NOT overlap with "src/bar.py"

        Args:
            path_a: First path (normalized)
            path_b: Second path (normalized)

        Returns:
            True if paths overlap
        """
        return (
            path_a == path_b
            or path_a.startswith(path_b + "/")
            or path_b.startswith(path_a + "/")
        )


# ════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════

def create_sprint_config(
    sprint_id: str,
    name: str,
    description: str,
    tasks: List[AgentExecutionConfig],
    **kwargs
) -> A2ASprintConfig:
    """
    Helper to create A2ASprintConfig with defaults.

    Args:
        sprint_id: Unique sprint identifier
        name: Sprint name
        description: Sprint description
        tasks: List of task configurations
        **kwargs: Additional config options

    Returns:
        A2ASprintConfig
    """
    return A2ASprintConfig(
        sprint_id=sprint_id,
        name=name,
        description=description,
        tasks=tasks,
        max_concurrent_tasks=kwargs.get("max_concurrent_tasks", 10),
        timeout_hours=kwargs.get("timeout_hours", 48),
        export_to_json=kwargs.get("export_to_json", False),
        langfuse_parent_trace_id=kwargs.get("langfuse_parent_trace_id"),
        metadata=kwargs.get("metadata", {})
    )
