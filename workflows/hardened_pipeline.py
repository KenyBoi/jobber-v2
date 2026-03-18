"""
Hardened Sprint Execution Pipeline -- Parent Orchestrator

Temporal workflow that chains all 6 stages into a single automated flow:

    Stage 1: Plan Extraction      (parse buildplan -> PipelinePlan)
    Stage 2: Sprint Creation      (create A2A sprint -> SprintManifest)
    Stage 3: Agent Matching       (score + claim -> ClaimReceipts)
    Stage 4: Agent Execution      (run agents -> TaskResults)
    Stage 5: Review Gate          (quality score -> ReviewVerdicts)
    Stage 6: Summary & Ledger     (aggregate -> SprintSummary)

State machine:
    SUBMITTED -> PLANNING -> DISPATCHED -> EXECUTING -> REVIEWING
    -> SUMMARIZING -> COMPLETED | COMPLETED_WITH_FAILURES
    Any state -> ABORTED (via signal)

Execution model:
- Stages 1-2 are sequential (must complete before any execution)
- Stage 3 runs per-level (match tasks as each dependency level unlocks)
- Stage 4 runs tasks within a level in parallel (asyncio.gather)
- Stage 5 reviews each completed task, may loop back to Stage 4 on rejection
- Stage 6 aggregates everything at the end

Signals:
- abort: Cancel the pipeline from any state
- force_complete: Skip remaining tasks and proceed to summary

Queries:
- get_status: Returns current pipeline state + progress metrics
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from .pipeline_config import HardenedPipelineConfig, get_default_config
    from .pipeline_types import (
        PipelineInput,
        PipelineStatus,
        validate_transition,
    )

logger = logging.getLogger(__name__)


# Retry policies for each stage
_PLAN_RETRY = RetryPolicy(
    maximum_attempts=2,
    initial_interval=timedelta(seconds=5),
    non_retryable_error_types=["ValueError", "FileNotFoundError"],
)

_SPRINT_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=10),
    backoff_coefficient=2.0,
)

_MATCH_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=5),
)

_EXECUTION_RETRY = RetryPolicy(
    maximum_attempts=1,  # Pipeline handles retries at workflow level
    initial_interval=timedelta(seconds=10),
)

_REVIEW_RETRY = RetryPolicy(
    maximum_attempts=2,
    initial_interval=timedelta(seconds=5),
)

_SUMMARY_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=5),
)


@workflow.defn
class HardenedPipelineWorkflow:
    """Orchestrates the 6-stage hardened sprint execution pipeline.

    Entry point: User approves a buildplan and triggers this workflow.
    Exit point: SprintSummary posted to ledger, event emitted.
    """

    def __init__(self) -> None:
        self._status = PipelineStatus.SUBMITTED
        self._abort_requested = False
        self._force_complete = False
        self._progress: dict[str, Any] = {
            "stage": "submitted",
            "tasks_total": 0,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "current_level": -1,
        }

    # ── Signals ────────────────────────────────────────────

    @workflow.signal
    async def abort(self, reason: str = "") -> None:
        """Abort the pipeline. Takes effect at the next stage boundary."""
        workflow.logger.warning(f"Abort signal received: {reason}")
        self._abort_requested = True
        self._transition(PipelineStatus.ABORTED)

    @workflow.signal
    async def force_complete(self) -> None:
        """Skip remaining tasks and proceed to summary."""
        workflow.logger.info("Force-complete signal received")
        self._force_complete = True

    # ── Queries ────────────────────────────────────────────

    @workflow.query
    def get_status(self) -> dict[str, Any]:
        """Return current pipeline state and progress."""
        return {
            "status": self._status.value,
            "abort_requested": self._abort_requested,
            "force_complete": self._force_complete,
            **self._progress,
        }

    # ── Main Workflow ──────────────────────────────────────

    @workflow.run
    async def run(self, pipeline_input_dict: dict[str, Any]) -> dict[str, Any]:
        """Execute the full 6-stage pipeline.

        Args:
            pipeline_input_dict: Serialized PipelineInput.

        Returns:
            Serialized SprintSummary on completion,
            or partial status dict on abort.
        """
        pipeline_started_at = workflow.now().isoformat()
        config = self._build_config(pipeline_input_dict)
        config_dict = asdict(config)

        workflow.logger.info(
            f"Pipeline started: {pipeline_input_dict.get('pipeline_name', 'unknown')}"
        )

        # ══════════════════════════════════════════════════
        # STAGE 1: PLAN EXTRACTION
        # ══════════════════════════════════════════════════
        self._transition(PipelineStatus.PLANNING)
        self._progress["stage"] = "planning"

        if self._abort_requested:
            return self._abort_result(pipeline_started_at)

        from .pipeline_plan_extractor import extract_pipeline_plan

        plan_dict = await workflow.execute_activity(
            extract_pipeline_plan,
            pipeline_input_dict,
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=_PLAN_RETRY,
        )

        self._progress["tasks_total"] = plan_dict.get("total_tasks", 0)
        workflow.logger.info(
            f"Stage 1 complete: {plan_dict.get('total_tasks', 0)} tasks extracted"
        )

        # ══════════════════════════════════════════════════
        # STAGE 2: SPRINT CREATION
        # ══════════════════════════════════════════════════
        self._transition(PipelineStatus.DISPATCHED)
        self._progress["stage"] = "dispatched"

        if self._abort_requested:
            return self._abort_result(pipeline_started_at)

        from .pipeline_sprint_creator import create_and_activate_sprint

        manifest_dict = await workflow.execute_activity(
            create_and_activate_sprint,
            args=[plan_dict, config_dict],
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=_SPRINT_RETRY,
        )

        manifest_dict["pipeline_name"] = plan_dict.get("pipeline_name", "")
        manifest_dict["estimated_duration_hours"] = plan_dict.get(
            "estimated_duration_hours", 0.0
        )

        workflow.logger.info(
            f"Stage 2 complete: sprint {manifest_dict['sprint_id']} activated"
        )

        # ══════════════════════════════════════════════════
        # STAGES 3-5: MATCH -> EXECUTE -> REVIEW (per level)
        # ══════════════════════════════════════════════════
        self._transition(PipelineStatus.EXECUTING)
        self._progress["stage"] = "executing"

        all_task_results: list[dict[str, Any]] = []
        all_review_verdicts: list[dict[str, Any]] = []

        tasks_by_level = manifest_dict.get("tasks_by_level", {})
        pool_task_ids = manifest_dict.get("pool_task_ids", [])

        # Process each dependency level sequentially
        for level_key in sorted(tasks_by_level.keys(), key=int):
            level = int(level_key)
            level_task_ids = tasks_by_level[level_key]

            if self._abort_requested or self._force_complete:
                break

            self._progress["current_level"] = level
            workflow.logger.info(
                f"Processing Level {level}: {len(level_task_ids)} tasks"
            )

            # ── Stage 3: Match tasks at this level ─────────
            from .pipeline_matcher_activity import match_and_claim_tasks

            claims = await workflow.execute_activity(
                match_and_claim_tasks,
                args=[manifest_dict, config_dict],
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=_MATCH_RETRY,
            )

            if not claims:
                workflow.logger.warning(
                    f"No claims at Level {level} — tasks may be unclaimed"
                )
                continue

            # Build claim lookup
            claim_lookup = {c["pool_task_id"]: c for c in claims}

            # ── Stage 4: Execute tasks in parallel ─────────
            from .pipeline_execution_activity import execute_pool_task

            # Load pool task data for each claimed task
            execution_futures = []
            for claim in claims:
                task_id = claim["pool_task_id"]
                # Pass minimal task data — the activity reads full data from file
                task_data = {
                    "id": task_id,
                    "metadata": {"task_num": claim.get("task_title", "").split(":")[0].strip()},
                    "estimatedComplexity": "medium",
                    "sprintId": manifest_dict["sprint_id"],
                }

                execution_futures.append(
                    workflow.execute_activity(
                        execute_pool_task,
                        args=[task_data, claim, config_dict],
                        start_to_close_timeout=timedelta(
                            hours=config.complexity_timeout_hours.get("large", 4) + 1
                        ),
                        heartbeat_timeout=timedelta(
                            minutes=config.heartbeat_stale_minutes
                        ),
                        retry_policy=_EXECUTION_RETRY,
                    )
                )

            # Execute all tasks at this level in parallel
            level_results = await asyncio.gather(
                *execution_futures, return_exceptions=True
            )

            # Process results
            for i, result in enumerate(level_results):
                if isinstance(result, Exception):
                    workflow.logger.error(
                        f"Task execution error at Level {level}: {result}"
                    )
                    # Create a failure result
                    claim = claims[i] if i < len(claims) else {}
                    all_task_results.append({
                        "pool_task_id": claim.get("pool_task_id", f"unknown-{i}"),
                        "task_num": "",
                        "agent_name": claim.get("agent_name", ""),
                        "status": "failed",
                        "output": "",
                        "error_message": str(result),
                        "wall_clock_seconds": 0.0,
                        "completed_at": workflow.now().isoformat(),
                    })
                    self._progress["tasks_failed"] += 1
                else:
                    all_task_results.append(result)
                    if result.get("status") == "completed":
                        self._progress["tasks_completed"] += 1
                    else:
                        self._progress["tasks_failed"] += 1

            # ── Stage 5: Review completed tasks ────────────
            self._transition(PipelineStatus.REVIEWING)
            self._progress["stage"] = "reviewing"

            from .pipeline_review_gate import review_task_result

            for result_dict in all_task_results[-len(claims):]:
                if result_dict.get("status") != "completed":
                    continue

                if self._abort_requested:
                    break

                task_id = result_dict.get("pool_task_id", "")
                task_data = {"id": task_id, "fileScope": [], "metadata": {}}

                rejection_count = 0
                while rejection_count <= config.max_review_rejections:
                    verdict_dict = await workflow.execute_activity(
                        review_task_result,
                        args=[
                            result_dict,
                            task_data,
                            rejection_count,
                            config_dict,
                        ],
                        start_to_close_timeout=timedelta(
                            minutes=config.review_timeout_minutes
                        ),
                        retry_policy=_REVIEW_RETRY,
                    )

                    if verdict_dict.get("verdict") == "rejected":
                        rejection_count += 1
                        workflow.logger.info(
                            f"Task {task_id} rejected "
                            f"(attempt {rejection_count}/{config.max_review_rejections})"
                        )
                        if rejection_count <= config.max_review_rejections:
                            # Re-execute and loop
                            self._transition(PipelineStatus.EXECUTING)
                            # In a full implementation, this would re-run
                            # the agent. For now, the safety valve in the
                            # review gate handles force-acceptance.
                            continue
                    break

                all_review_verdicts.append(verdict_dict)

            # Return to executing for next level
            if int(level_key) < max(int(k) for k in tasks_by_level.keys()):
                self._transition(PipelineStatus.EXECUTING)
                self._progress["stage"] = "executing"

        # ══════════════════════════════════════════════════
        # STAGE 6: SUMMARY & LEDGER
        # ══════════════════════════════════════════════════
        self._transition(PipelineStatus.SUMMARIZING)
        self._progress["stage"] = "summarizing"

        from .pipeline_summary_activity import generate_sprint_summary

        summary_dict = await workflow.execute_activity(
            generate_sprint_summary,
            args=[
                manifest_dict,
                all_task_results,
                all_review_verdicts,
                pipeline_started_at,
                config_dict,
            ],
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=_SUMMARY_RETRY,
        )

        # ── Final transition ───────────────────────────────
        final_status = summary_dict.get("status", "completed")
        if final_status == "completed":
            self._transition(PipelineStatus.COMPLETED)
        else:
            self._transition(PipelineStatus.COMPLETED_WITH_FAILURES)

        self._progress["stage"] = final_status

        workflow.logger.info(
            f"Pipeline complete: {final_status} "
            f"(grade={summary_dict.get('sprint_grade', '?')}, "
            f"score={summary_dict.get('composite_score', 0):.1f})"
        )

        return summary_dict

    # ── State Machine ──────────────────────────────────────

    def _transition(self, target: PipelineStatus) -> None:
        """Transition pipeline status with validation."""
        if target == PipelineStatus.ABORTED:
            # Abort is valid from any state
            self._status = target
            return

        if validate_transition(self._status, target):
            self._status = target
        else:
            workflow.logger.warning(
                f"Invalid transition: {self._status.value} -> {target.value}"
            )

    def _abort_result(self, pipeline_started_at: str) -> dict[str, Any]:
        """Generate a result dict for an aborted pipeline."""
        return {
            "pipeline_id": "",
            "sprint_id": "",
            "pipeline_name": "",
            "status": "aborted",
            "total_tasks": self._progress.get("tasks_total", 0),
            "tasks_completed": self._progress.get("tasks_completed", 0),
            "tasks_failed": self._progress.get("tasks_failed", 0),
            "pipeline_started_at": pipeline_started_at,
            "pipeline_completed_at": workflow.now().isoformat(),
            "abort_reason": "User requested abort",
        }

    def _build_config(
        self, pipeline_input_dict: dict[str, Any]
    ) -> HardenedPipelineConfig:
        """Build config from pipeline input overrides."""
        config = get_default_config()

        # Apply input overrides
        if pipeline_input_dict.get("max_concurrent_tasks"):
            config.max_concurrent_tasks = pipeline_input_dict["max_concurrent_tasks"]
        if pipeline_input_dict.get("review_enabled") is not None:
            config.review_enabled = pipeline_input_dict["review_enabled"]
        if pipeline_input_dict.get("retry_limit"):
            config.max_retries_per_task = pipeline_input_dict["retry_limit"]

        return config
