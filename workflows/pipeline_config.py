"""
Hardened Sprint Execution Pipeline -- Configuration

All configurable parameters with fail-safe defaults.
No silent overrides: missing fields use these defaults (fail-closed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# Project root used for default paths
_PROJECT_ROOT = Path(r"C:\Users\kenne\algotrendy\algotrendy-v6")
_A2A_DATA_DIR = Path.home() / ".claude" / "mcp-servers" / "admem-a2a" / "data" / "algotrendy-v6"


@dataclass
class HardenedPipelineConfig:
    """Configuration for the Hardened Pipeline.

    All defaults are fail-safe:
    - Review is ON by default (quality gate active)
    - Timeouts are conservative (not too short)
    - Events are emitted (observability ON)
    - Langfuse tracing is enabled
    """

    # ── Stage 1: Plan Extraction ──────────────────────────
    supported_formats: list[str] = field(
        default_factory=lambda: ["tasks_md", "json"]
    )

    # ── Stage 2: Sprint Creation ──────────────────────────
    a2a_data_dir: str = str(_A2A_DATA_DIR)
    """Path to A2A MCP server data directory."""

    a2a_project_id: str = "algotrendy-v6"
    """Stable project identifier shared across filesystem and Supabase stores."""

    canonical_pool_backend: str = "supabase"
    """Canonical pool store. Filesystem A2A is mirror/fallback only."""

    supabase_schema: str = "public"
    """Supabase schema for unified pool control-plane tables."""

    supabase_sprints_table: str = "unified_sprints"
    """Canonical sprint table name when using Supabase-backed pool state."""

    supabase_jobs_table: str = "unified_jobs"
    """Canonical job table name when using Supabase-backed pool state."""

    supabase_job_dependencies_table: str = "unified_job_dependencies"
    """Dependency edge table for the unified job protocol."""

    supabase_job_claims_table: str = "unified_job_claims"
    """Claim lease table for cross-agent coordination."""

    supabase_job_events_table: str = "unified_job_events"
    """Append-only event table for auditability and Hatchet pickup diagnostics."""

    # ── Stage 3: Matching ─────────────────────────────────
    matching_poll_interval_seconds: int = 30
    """How often the pipeline checks for ready tasks to match."""

    escalation_thresholds_minutes: list[int] = field(
        default_factory=lambda: [10, 30, 60]
    )
    """Minutes before escalation tiers kick in:
    - 10 min: Lower minimum score by 10
    - 30 min: Accept skill match >= 40
    - 60 min: Mark needs_human_assignment
    """

    minimum_acceptable_score: int = 50
    """Minimum compatibility score for auto-claim."""

    minimum_skill_match: int = 60
    """Minimum skill match percentage for auto-claim."""

    # ── Stage 4: Execution ────────────────────────────────
    complexity_timeout_hours: dict[str, int] = field(
        default_factory=lambda: {"small": 1, "medium": 2, "large": 4}
    )
    """Per-complexity timeout for agent execution."""

    max_retries_per_task: int = 2
    """Maximum retries before a task is permanently failed."""

    heartbeat_interval_seconds: int = 60
    """Expected heartbeat interval during agent execution."""

    heartbeat_stale_minutes: int = 5
    """Minutes without heartbeat before task is considered stale."""

    # ── Stage 5: Review Gate ──────────────────────────────
    review_enabled: bool = True
    """Whether quality review is active. Disable only for testing."""

    review_accept_threshold: int = 60
    """Quality score >= this -> accepted."""

    review_accept_with_notes_threshold: int = 40
    """Quality score >= this but < accept_threshold -> accepted_with_notes."""

    max_review_rejections: int = 2
    """After this many rejections, force-accept with notes."""

    review_timeout_minutes: int = 10
    """Max time for review before auto-accept with score=50."""

    # ── Stage 6: Summary ──────────────────────────────────
    ledger_output_dir: str = str(_PROJECT_ROOT / "ledgers" / "sprint-reports")
    """Directory for dispatch reports and sprint summaries."""

    emit_completion_event: bool = True
    """Whether to emit sprint_complete via EventRouter."""

    # ── Global ────────────────────────────────────────────
    max_concurrent_tasks: int = 10
    """Maximum tasks executing in parallel across the sprint."""

    pipeline_timeout_hours: int = 48
    """Overall pipeline timeout (safety net)."""

    langfuse_enabled: bool = True
    """Whether Langfuse tracing spans are created."""

    project_root: str = str(_PROJECT_ROOT)
    """Project root for file resolution."""

    task_queue: str = "hardened-pipeline"
    """Temporal task queue for pipeline workflows."""

    agent_task_queue: str = "agent-execution"
    """Temporal task queue for agent execution child workflows."""


def get_default_config() -> HardenedPipelineConfig:
    """Return the default fail-safe configuration."""
    return HardenedPipelineConfig()
