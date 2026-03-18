"""
Hardened Sprint Execution Pipeline -- Type Definitions

All data contracts for the 6-stage pipeline that connects buildplan approval
to automated sprint execution, agent matching, review, and ledger posting.

Stages:
    1. Plan Extraction   -> PipelinePlan
    2. Sprint Creation   -> SprintManifest
    3. Agent Matching    -> ClaimReceipt
    4. Agent Execution   -> TaskResult
    5. Review Gate       -> ReviewVerdict
    6. Summary & Ledger  -> SprintSummary
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal


# ════════════════════════════════════════════════════════════
# PIPELINE STATE MACHINE
# ════════════════════════════════════════════════════════════


class PipelineStatus(str, Enum):
    """Pipeline lifecycle status.

    State machine:
        SUBMITTED -> PLANNING -> DISPATCHED -> EXECUTING -> REVIEWING
        -> SUMMARIZING -> COMPLETED | COMPLETED_WITH_FAILURES
        Any state -> ABORTED (via signal)
        REVIEWING -> EXECUTING (re-queue on rejection)
    """
    SUBMITTED = "submitted"
    PLANNING = "planning"
    DISPATCHED = "dispatched"
    EXECUTING = "executing"
    REVIEWING = "reviewing"
    SUMMARIZING = "summarizing"
    COMPLETED = "completed"
    COMPLETED_WITH_FAILURES = "completed_with_failures"
    ABORTED = "aborted"


PIPELINE_TRANSITIONS: dict[PipelineStatus, list[PipelineStatus]] = {
    PipelineStatus.SUBMITTED: [PipelineStatus.PLANNING, PipelineStatus.ABORTED],
    PipelineStatus.PLANNING: [PipelineStatus.DISPATCHED, PipelineStatus.ABORTED],
    PipelineStatus.DISPATCHED: [PipelineStatus.EXECUTING, PipelineStatus.ABORTED],
    PipelineStatus.EXECUTING: [
        PipelineStatus.REVIEWING,
        PipelineStatus.EXECUTING,  # re-queue from review rejection
        PipelineStatus.ABORTED,
    ],
    PipelineStatus.REVIEWING: [
        PipelineStatus.SUMMARIZING,
        PipelineStatus.EXECUTING,  # re-queue
        PipelineStatus.ABORTED,
    ],
    PipelineStatus.SUMMARIZING: [
        PipelineStatus.COMPLETED,
        PipelineStatus.COMPLETED_WITH_FAILURES,
        PipelineStatus.ABORTED,
    ],
    PipelineStatus.COMPLETED: [],
    PipelineStatus.COMPLETED_WITH_FAILURES: [],
    PipelineStatus.ABORTED: [],
}


def validate_transition(current: PipelineStatus, target: PipelineStatus) -> bool:
    """Check if a state transition is valid per the state machine."""
    return target in PIPELINE_TRANSITIONS.get(current, [])


# ════════════════════════════════════════════════════════════
# STAGE 1: PLAN EXTRACTION
# ════════════════════════════════════════════════════════════


@dataclass
class PipelineInput:
    """Input to the Hardened Pipeline -- provided by the user trigger.

    This is the single entry point. The user approves a buildplan and
    provides this input to kick off the entire automated flow.
    """
    buildplan_path: str
    """Path to tasks.md, PDR, or JSON plan file."""

    buildplan_format: Literal["tasks_md", "pdr", "json"]
    """Format of the buildplan file."""

    project_root: str
    """Root directory of the project (e.g., algotrendy-v6 path)."""

    pipeline_name: str
    """Human-readable name for ledger/logs (e.g., 'Production Fixes Sprint')."""

    branch_name: str | None = None
    """Git branch for this sprint. Auto-generated if None."""

    max_concurrent_tasks: int = 10
    """Maximum tasks executing in parallel."""

    task_timeout_hours: int = 4
    """Default timeout per task (overridden by complexity)."""

    retry_limit: int = 2
    """Maximum retries per failed task."""

    review_enabled: bool = True
    """Whether Stage 5 (review gate) is active."""

    langfuse_trace_id: str | None = None
    """Optional parent Langfuse trace to attach to."""


@dataclass
class TaskDefinition:
    """Single task extracted from a buildplan."""
    task_num: str
    """Identifier within the buildplan (e.g., 'VERS-001', 'TASK-3.1')."""

    title: str
    """Short title for display."""

    description: str
    """Full task description with acceptance criteria."""

    level: int
    """Dependency level. 0 = no dependencies (immediately executable)."""

    depends_on: list[str] = field(default_factory=list)
    """Task nums this depends on."""

    file_scope: list[str] = field(default_factory=list)
    """Files this task will modify (for conflict detection)."""

    suggested_agent: str | None = None
    """Agent suggested in the buildplan, or None for matcher to decide."""

    priority: int = 5
    """Priority 0 (highest) to 10 (lowest)."""

    complexity: Literal["small", "medium", "large"] = "medium"
    """Estimated complexity, drives timeout and scoring weight."""

    tags: list[str] = field(default_factory=list)
    """Skill/domain tags for agent matching (e.g., ['python', 'testing'])."""

    category: Literal[
        "feature", "fix", "security", "analysis", "devops", "review", "docs"
    ] = "feature"
    """Task category for routing and reporting."""


@dataclass
class PipelinePlan:
    """Fully parsed buildplan ready for sprint creation.

    Output of Stage 1 (plan extraction). Input to Stage 2 (sprint creation).
    """
    pipeline_id: str
    """Unique pipeline identifier (e.g., 'hep-a1b2c3d4')."""

    pipeline_name: str
    """Human-readable name."""

    tasks: list[TaskDefinition]
    """All extracted tasks."""

    levels: dict[int, list[str]]
    """Dependency level -> list of task_nums at that level."""

    branch_name: str
    """Git branch for this sprint."""

    done_criteria: list[str]
    """Criteria for sprint completion."""

    agents_required: list[str]
    """Unique agent names needed (from suggested_agent + tag inference)."""

    total_tasks: int
    """Total number of tasks."""

    max_parallelism: int
    """Maximum tasks at any single dependency level."""

    estimated_duration_hours: float
    """Weighted estimate: small=1h, medium=3h, large=6h."""

    extracted_at: str
    """ISO timestamp of extraction."""


# ════════════════════════════════════════════════════════════
# STAGE 2: SPRINT CREATION
# ════════════════════════════════════════════════════════════


@dataclass
class SprintManifest:
    """Sprint creation result with full task mapping.

    Output of Stage 2. Provides the mapping from buildplan task_nums
    to A2A pool task IDs, needed by all subsequent stages.
    """
    pipeline_id: str
    sprint_id: str
    """A2A sprint ID (e.g., 'spr-a1b2c3d4')."""

    task_id_map: dict[str, str]
    """task_num -> pool_task_id mapping."""

    pool_task_ids: list[str]
    """All pool task IDs in creation order."""

    tasks_by_level: dict[int, list[str]]
    """dependency level -> pool_task_ids at that level."""

    dispatch_report_path: str
    """Path to the generated DISPATCH_REPORT.md in ledgers/."""

    activated_at: str
    """ISO timestamp of sprint activation."""

    branch_name: str


# ════════════════════════════════════════════════════════════
# STAGE 3: AGENT MATCHING
# ════════════════════════════════════════════════════════════


@dataclass
class ClaimReceipt:
    """Record of a successful agent-task claim.

    Produced by Stage 3 when the matcher daemon assigns an agent
    to a pool task via compatibility scoring.
    """
    pool_task_id: str
    agent_name: str
    compatibility_score: float
    """Overall score 0-100 from the 7-component scorer."""

    score_breakdown: dict[str, float]
    """Per-component scores: skill, tool, availability, reliability, tier, domain, momentum."""

    claimed_at: str
    task_title: str


# ════════════════════════════════════════════════════════════
# STAGE 4: AGENT EXECUTION
# ════════════════════════════════════════════════════════════


@dataclass
class TaskResult:
    """Result of a single task execution.

    Produced by Stage 4 when an agent completes (or permanently fails)
    a task. This is the primary input to Stage 5 (review).
    """
    pool_task_id: str
    task_num: str
    agent_name: str
    status: Literal["completed", "failed"]
    output: str
    """Agent's completion summary."""

    artifacts: list[str] = field(default_factory=list)
    """Artifact names stored in A2A."""

    files_changed: list[str] = field(default_factory=list)
    """Actual files modified by the agent."""

    tests_written: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    wall_clock_seconds: float = 0.0
    retry_count: int = 0
    error_message: str | None = None
    completed_at: str = ""


# ════════════════════════════════════════════════════════════
# STAGE 5: REVIEW GATE
# ════════════════════════════════════════════════════════════


@dataclass
class ReviewVerdict:
    """Result of spec-judge review for a completed task.

    Quality scoring uses the Agent Scoring Algorithm v1:
    - test_pass_rate (25%)
    - zero_regressions (25%)
    - code_review (20%)
    - commit_compliance (15%)
    - deliverable_completeness (15%)
    """
    pool_task_id: str
    task_num: str
    agent_name: str
    verdict: Literal["accepted", "accepted_with_notes", "rejected"]
    quality_score: float
    """Composite quality score 0-100."""

    score_breakdown: dict[str, float] = field(default_factory=dict)
    """Per-dimension scores."""

    feedback: str = ""
    """Textual feedback for the agent (especially on rejection)."""

    reviewed_at: str = ""
    review_agent: str = "spec-judge"


# ════════════════════════════════════════════════════════════
# STAGE 6: SPRINT SUMMARY
# ════════════════════════════════════════════════════════════


@dataclass
class SprintSummary:
    """Final sprint build summary -- the terminal output of the pipeline.

    Posted to ledgers/sprint-reports/{sprint_id}_SUMMARY.md and
    emitted as a sprint_complete event via EventRouter.
    """
    pipeline_id: str
    sprint_id: str
    pipeline_name: str
    status: Literal["completed", "completed_with_failures", "aborted"]

    # Task metrics
    total_tasks: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_rejected_then_accepted: int = 0
    completion_rate: float = 0.0
    """completed / total (0.0 - 1.0)."""

    # Quality metrics
    average_quality_score: float = 0.0
    """Mean quality_score across all reviewed tasks."""

    sprint_grade: str = "F"
    """Grade from scoring algorithm: S/A/B/C/D/F."""

    composite_score: float = 0.0
    """Complexity-weighted quality score."""

    # Timing
    pipeline_started_at: str = ""
    pipeline_completed_at: str = ""
    total_duration_seconds: float = 0.0
    estimated_duration_hours: float = 0.0
    actual_duration_hours: float = 0.0
    schedule_accuracy: float = 0.0
    """actual / estimated ratio. <1.0 means faster than estimated."""

    # Detailed results
    task_results: list[TaskResult] = field(default_factory=list)
    review_verdicts: list[ReviewVerdict] = field(default_factory=list)
    agent_scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    """agent_name -> {tasks_completed, avg_quality, total_time, ...}."""

    # File outputs
    summary_report_path: str = ""
    dispatch_report_path: str = ""
    merged_metrics_path: str = ""
    operator_review_path: str = ""
    promotion_evidence_path: str = ""


# ════════════════════════════════════════════════════════════
# GRADE THRESHOLDS
# ════════════════════════════════════════════════════════════

GRADE_THRESHOLDS: list[tuple[float, str]] = [
    (95.0, "S"),
    (85.0, "A"),
    (75.0, "B"),
    (60.0, "C"),
    (40.0, "D"),
    (0.0, "F"),
]


def compute_grade(composite_score: float) -> str:
    """Compute letter grade from composite score."""
    for threshold, grade in GRADE_THRESHOLDS:
        if composite_score >= threshold:
            return grade
    return "F"


# ════════════════════════════════════════════════════════════
# COMPLEXITY WEIGHTS
# ════════════════════════════════════════════════════════════

COMPLEXITY_HOURS: dict[str, float] = {
    "small": 1.0,
    "medium": 3.0,
    "large": 6.0,
}

COMPLEXITY_WEIGHT: dict[str, float] = {
    "small": 1.0,
    "medium": 2.0,
    "large": 3.0,
}
