"""
Hardened Pipeline -- Stage 6: Sprint Summary & Ledger Posting

Temporal activity that aggregates all task results and review verdicts
into a SprintSummary, generates a markdown report to the ledger, and
optionally emits a sprint_complete event via EventRouter.

Integration points:
- Grade computation: pipeline_types.compute_grade(), GRADE_THRESHOLDS
- Complexity weights: pipeline_types.COMPLEXITY_WEIGHT
- EventRouter: agent_builder/event_router.py (optional)
- Ledger output: ledgers/sprint-reports/{sprint_id}_SUMMARY.md
"""

from __future__ import annotations

import json
import logging
import importlib.util
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from temporalio import activity

from .pipeline_config import HardenedPipelineConfig, get_default_config
from .pipeline_types import (
    COMPLEXITY_WEIGHT,
    ReviewVerdict,
    SprintSummary,
    TaskResult,
    compute_grade,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# SUMMARY ACTIVITY
# ════════════════════════════════════════════════════════════


@activity.defn
async def generate_sprint_summary(
    manifest_dict: dict[str, Any],
    task_results: list[dict[str, Any]],
    review_verdicts: list[dict[str, Any]],
    pipeline_started_at: str,
    config_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate sprint summary, write ledger report, emit event.

    Args:
        manifest_dict: Serialized SprintManifest from Stage 2.
        task_results: List of serialized TaskResults from Stage 4.
        review_verdicts: List of serialized ReviewVerdicts from Stage 5.
        pipeline_started_at: ISO timestamp of pipeline start.
        config_dict: Optional serialized HardenedPipelineConfig.

    Returns:
        Serialized SprintSummary.
    """
    config = _config_from_dict(config_dict)
    now = datetime.now()

    # ── Parse inputs ───────────────────────────────────────
    results = [_result_from_dict(r) for r in task_results]
    verdicts = [_verdict_from_dict(v) for v in review_verdicts]

    pipeline_id = manifest_dict["pipeline_id"]
    sprint_id = manifest_dict["sprint_id"]
    pipeline_name = manifest_dict.get("pipeline_name", sprint_id)

    # ── Compute metrics ────────────────────────────────────
    total_tasks = len(results)
    tasks_completed = sum(1 for r in results if r.status == "completed")
    tasks_failed = sum(1 for r in results if r.status == "failed")
    tasks_rejected_then_accepted = sum(
        1 for v in verdicts if v.verdict == "accepted_with_notes"
    )

    completion_rate = tasks_completed / total_tasks if total_tasks > 0 else 0.0

    # Average quality score from verdicts
    verdict_scores = [v.quality_score for v in verdicts if v.quality_score > 0]
    avg_quality = (
        sum(verdict_scores) / len(verdict_scores)
        if verdict_scores else 0.0
    )

    # Complexity-weighted composite score
    composite_score = _compute_composite_score(results, verdicts, manifest_dict)

    # Grade
    sprint_grade = compute_grade(composite_score)

    # Timing
    try:
        started = datetime.fromisoformat(pipeline_started_at)
        total_duration = (now - started).total_seconds()
    except (ValueError, TypeError):
        total_duration = 0.0

    actual_hours = total_duration / 3600
    estimated_hours = manifest_dict.get("estimated_duration_hours", 0.0)
    schedule_accuracy = (
        actual_hours / estimated_hours if estimated_hours > 0 else 0.0
    )

    # Per-agent scores
    agent_scores = _compute_agent_scores(results, verdicts)

    # ── Determine status ───────────────────────────────────
    if tasks_failed == 0:
        status = "completed"
    elif tasks_completed > 0:
        status = "completed_with_failures"
    else:
        status = "completed_with_failures"

    # ── Build summary ──────────────────────────────────────
    summary = SprintSummary(
        pipeline_id=pipeline_id,
        sprint_id=sprint_id,
        pipeline_name=pipeline_name,
        status=status,
        total_tasks=total_tasks,
        tasks_completed=tasks_completed,
        tasks_failed=tasks_failed,
        tasks_rejected_then_accepted=tasks_rejected_then_accepted,
        completion_rate=round(completion_rate, 3),
        average_quality_score=round(avg_quality, 1),
        sprint_grade=sprint_grade,
        composite_score=round(composite_score, 1),
        pipeline_started_at=pipeline_started_at,
        pipeline_completed_at=now.isoformat(),
        total_duration_seconds=round(total_duration, 1),
        estimated_duration_hours=estimated_hours,
        actual_duration_hours=round(actual_hours, 2),
        schedule_accuracy=round(schedule_accuracy, 2),
        task_results=results,
        review_verdicts=verdicts,
        agent_scores=agent_scores,
    )

    summary.summary_report_path = str(
        Path(config.ledger_output_dir) / f"{summary.sprint_id}_SUMMARY.md"
    )
    merged_metrics = _build_merged_metrics(summary)
    summary.dispatch_report_path = manifest_dict.get("dispatch_report_path", "")
    summary.merged_metrics_path = str(
        _write_json_artifact(
            summary.sprint_id,
            "MERGED_METRICS",
            merged_metrics,
            config,
        )
    )
    summary.operator_review_path = str(
        _write_operator_review(summary, merged_metrics, config)
    )
    summary.promotion_evidence_path = str(
        _write_json_artifact(
            summary.sprint_id,
            "PROMOTION_EVIDENCE",
            _build_promotion_evidence(summary, merged_metrics),
            config,
        )
    )
    report_path = _write_summary_report(summary, config)
    summary.summary_report_path = str(report_path)
    # Rewrite once paths are known so the operator-facing summary is self-contained.
    _write_summary_report(summary, config)

    # ── Emit completion event ──────────────────────────────
    if config.emit_completion_event:
        _emit_completion_event(summary)

    # ── Update sprint JSON ─────────────────────────────────
    _update_sprint_status(
        Path(config.a2a_data_dir) / "sprints",
        sprint_id,
        status,
        summary,
    )

    logger.info(
        f"Sprint {sprint_id} summary: {status} "
        f"({tasks_completed}/{total_tasks} tasks, "
        f"grade={sprint_grade}, score={composite_score:.1f})"
    )

    return _summary_to_dict(summary)


# ════════════════════════════════════════════════════════════
# SCORING
# ════════════════════════════════════════════════════════════


def _compute_composite_score(
    results: list[TaskResult],
    verdicts: list[ReviewVerdict],
    manifest_dict: dict[str, Any],
) -> float:
    """Compute complexity-weighted composite quality score.

    Each task's quality score is weighted by its complexity:
    - small: 1x
    - medium: 2x
    - large: 3x

    This ensures that successfully completing a large task
    contributes more to the overall sprint grade.
    """
    # Map task_id -> complexity from pool task data
    task_id_map = manifest_dict.get("task_id_map", {})

    # Build verdict lookup
    verdict_lookup = {v.pool_task_id: v for v in verdicts}

    total_weight = 0.0
    weighted_sum = 0.0

    for result in results:
        verdict = verdict_lookup.get(result.pool_task_id)
        if not verdict:
            continue

        # Determine complexity weight
        # Try to get from result parameters or default to medium
        complexity = "medium"
        try:
            output = json.loads(result.output) if isinstance(result.output, str) else result.output
            if isinstance(output, dict):
                complexity = output.get("complexity", "medium")
        except (json.JSONDecodeError, TypeError):
            pass

        weight = COMPLEXITY_WEIGHT.get(complexity, 2.0)
        weighted_sum += verdict.quality_score * weight
        total_weight += weight

    if total_weight > 0:
        return weighted_sum / total_weight
    return 0.0


def _compute_agent_scores(
    results: list[TaskResult],
    verdicts: list[ReviewVerdict],
) -> dict[str, dict[str, Any]]:
    """Compute per-agent performance metrics."""
    agent_data: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "tasks_completed": 0,
        "tasks_failed": 0,
        "quality_scores": [],
        "total_time_seconds": 0.0,
        "files_changed": [],
    })

    # Map verdicts by task
    verdict_lookup = {v.pool_task_id: v for v in verdicts}

    for result in results:
        agent = result.agent_name
        if result.status == "completed":
            agent_data[agent]["tasks_completed"] += 1
        else:
            agent_data[agent]["tasks_failed"] += 1

        agent_data[agent]["total_time_seconds"] += result.wall_clock_seconds
        agent_data[agent]["files_changed"].extend(result.files_changed)

        verdict = verdict_lookup.get(result.pool_task_id)
        if verdict and verdict.quality_score > 0:
            agent_data[agent]["quality_scores"].append(verdict.quality_score)

    # Compute averages
    scores: dict[str, dict[str, Any]] = {}
    for agent, data in agent_data.items():
        q_scores = data["quality_scores"]
        scores[agent] = {
            "tasks_completed": data["tasks_completed"],
            "tasks_failed": data["tasks_failed"],
            "avg_quality": (
                round(sum(q_scores) / len(q_scores), 1)
                if q_scores else 0.0
            ),
            "total_time_seconds": round(data["total_time_seconds"], 1),
            "unique_files_changed": len(set(data["files_changed"])),
        }

    return scores


# ════════════════════════════════════════════════════════════
# REPORT GENERATION
# ════════════════════════════════════════════════════════════


def _write_summary_report(
    summary: SprintSummary,
    config: HardenedPipelineConfig,
) -> Path:
    """Generate markdown summary report to ledger."""
    ledger_dir = Path(config.ledger_output_dir)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    report_path = ledger_dir / f"{summary.sprint_id}_SUMMARY.md"

    # Task results table
    task_rows = []
    verdict_lookup = {v.pool_task_id: v for v in summary.review_verdicts}
    for result in summary.task_results:
        verdict = verdict_lookup.get(result.pool_task_id)
        quality = f"{verdict.quality_score:.0f}" if verdict else "-"
        v_str = verdict.verdict if verdict else "-"
        time_str = f"{result.wall_clock_seconds:.0f}s"
        task_rows.append(
            f"| {result.task_num} | {result.agent_name} | "
            f"{result.status} | {v_str} | {quality} | {time_str} |"
        )

    # Agent performance table
    agent_rows = []
    for agent, scores in summary.agent_scores.items():
        agent_rows.append(
            f"| {agent} | {scores['tasks_completed']} | "
            f"{scores['tasks_failed']} | {scores['avg_quality']:.1f} | "
            f"{scores['total_time_seconds']:.0f}s | "
            f"{scores['unique_files_changed']} |"
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    report = f"""# Sprint Summary: {summary.pipeline_name}

**Date**: {now}
**Pipeline ID**: `{summary.pipeline_id}`
**Sprint ID**: `{summary.sprint_id}`
**Status**: {summary.status.upper()}
**Grade**: **{summary.sprint_grade}** (score: {summary.composite_score:.1f})

---

## Metrics

| Metric | Value |
|--------|-------|
| Total Tasks | {summary.total_tasks} |
| Completed | {summary.tasks_completed} |
| Failed | {summary.tasks_failed} |
| Rejected then Accepted | {summary.tasks_rejected_then_accepted} |
| Completion Rate | {summary.completion_rate:.1%} |
| Average Quality | {summary.average_quality_score:.1f} |
| Estimated Duration | {summary.estimated_duration_hours:.1f}h |
| Actual Duration | {summary.actual_duration_hours:.2f}h |
| Schedule Accuracy | {summary.schedule_accuracy:.2f}x |

---

## Task Results

| Task # | Agent | Status | Review | Quality | Time |
|--------|-------|--------|--------|---------|------|
{chr(10).join(task_rows)}

---

## Agent Performance

| Agent | Completed | Failed | Avg Quality | Time | Files |
|-------|-----------|--------|-------------|------|-------|
{chr(10).join(agent_rows)}

---

## Timeline

- **Pipeline Started**: {summary.pipeline_started_at}
- **Pipeline Completed**: {summary.pipeline_completed_at}
- **Total Duration**: {summary.total_duration_seconds:.0f}s ({summary.actual_duration_hours:.2f}h)

---

## Files

- Summary Report: `{report_path}`
- Dispatch Report: `{summary.dispatch_report_path}`
- Merged Metrics: `{summary.merged_metrics_path or "(written after summary generation)"}`
- Operator Review: `{summary.operator_review_path or "(written after summary generation)"}`
- Promotion Evidence: `{summary.promotion_evidence_path or "(written after summary generation)"}`
- Sprint JSON: `{config.a2a_data_dir}/sprints/{summary.sprint_id}.json`
"""

    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Summary report written: {report_path}")
    return report_path


def _build_merged_metrics(summary: SprintSummary) -> dict[str, Any]:
    """Assemble execution, review, and promotion-ready metrics in one payload."""
    verdict_lookup = {v.pool_task_id: v for v in summary.review_verdicts}
    verdict_counts: dict[str, int] = defaultdict(int)
    status_counts: dict[str, int] = defaultdict(int)
    promotion_counts = {
        "promotion_ready": 0,
        "manual_review_required": 0,
        "blocked": 0,
    }
    total_tests_passed = 0
    total_tests_failed = 0
    total_tests_written = 0
    total_artifacts = 0
    total_files_changed = 0
    task_metrics: list[dict[str, Any]] = []

    for result in summary.task_results:
        verdict = verdict_lookup.get(result.pool_task_id)
        review_verdict = verdict.verdict if verdict else "missing_review"
        verdict_counts[review_verdict] += 1
        status_counts[result.status] += 1
        total_tests_passed += result.tests_passed
        total_tests_failed += result.tests_failed
        total_tests_written += result.tests_written
        total_artifacts += len(result.artifacts)
        total_files_changed += len(result.files_changed)
        promotion_status = _classify_promotion_status(result, verdict)
        promotion_counts[promotion_status] += 1
        task_metrics.append(
            {
                "pool_task_id": result.pool_task_id,
                "task_num": result.task_num,
                "agent_name": result.agent_name,
                "execution_status": result.status,
                "review_verdict": review_verdict,
                "quality_score": verdict.quality_score if verdict else 0.0,
                "promotion_status": promotion_status,
                "tests_written": result.tests_written,
                "tests_passed": result.tests_passed,
                "tests_failed": result.tests_failed,
                "artifacts_count": len(result.artifacts),
                "files_changed_count": len(result.files_changed),
                "wall_clock_seconds": result.wall_clock_seconds,
            }
        )

    return {
        "generated_at": datetime.now().isoformat(),
        "pipeline": {
            "pipeline_id": summary.pipeline_id,
            "pipeline_name": summary.pipeline_name,
            "sprint_id": summary.sprint_id,
            "status": summary.status,
            "grade": summary.sprint_grade,
        },
        "headline_metrics": {
            "total_tasks": summary.total_tasks,
            "tasks_completed": summary.tasks_completed,
            "tasks_failed": summary.tasks_failed,
            "tasks_rejected_then_accepted": summary.tasks_rejected_then_accepted,
            "completion_rate": summary.completion_rate,
            "average_quality_score": summary.average_quality_score,
            "composite_score": summary.composite_score,
            "estimated_duration_hours": summary.estimated_duration_hours,
            "actual_duration_hours": summary.actual_duration_hours,
            "schedule_accuracy": summary.schedule_accuracy,
        },
        "review_metrics": {
            "verdict_counts": dict(verdict_counts),
            "status_counts": dict(status_counts),
            "total_tests_written": total_tests_written,
            "total_tests_passed": total_tests_passed,
            "total_tests_failed": total_tests_failed,
            "total_artifacts": total_artifacts,
            "total_files_changed": total_files_changed,
        },
        "promotion_metrics": promotion_counts,
        "agent_scores": summary.agent_scores,
        "tasks": task_metrics,
    }


def _build_promotion_evidence(
    summary: SprintSummary,
    merged_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Build operator-facing evidence for promotion decisions."""
    verdict_lookup = {v.pool_task_id: v for v in summary.review_verdicts}
    evidence = []

    for result in summary.task_results:
        verdict = verdict_lookup.get(result.pool_task_id)
        promotion_status = _classify_promotion_status(result, verdict)
        evidence.append(
            {
                "pool_task_id": result.pool_task_id,
                "task_num": result.task_num,
                "agent_name": result.agent_name,
                "promotion_status": promotion_status,
                "recommended_action": _promotion_action_for_status(promotion_status),
                "execution_status": result.status,
                "review_verdict": verdict.verdict if verdict else "missing_review",
                "quality_score": verdict.quality_score if verdict else 0.0,
                "feedback": verdict.feedback if verdict else "Missing review verdict",
                "score_breakdown": verdict.score_breakdown if verdict else {},
                "tests": {
                    "written": result.tests_written,
                    "passed": result.tests_passed,
                    "failed": result.tests_failed,
                },
                "artifacts": result.artifacts,
                "files_changed": result.files_changed,
                "completed_at": result.completed_at,
                "reviewed_at": verdict.reviewed_at if verdict else "",
            }
        )

    return {
        "generated_at": datetime.now().isoformat(),
        "sprint_id": summary.sprint_id,
        "pipeline_id": summary.pipeline_id,
        "summary_report_path": summary.summary_report_path,
        "operator_review_path": summary.operator_review_path,
        "merged_metrics": merged_metrics["headline_metrics"],
        "promotion_metrics": merged_metrics["promotion_metrics"],
        "evidence": evidence,
    }


def _write_operator_review(
    summary: SprintSummary,
    merged_metrics: dict[str, Any],
    config: HardenedPipelineConfig,
) -> Path:
    """Write the consolidated operator review document."""
    ledger_dir = Path(config.ledger_output_dir)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    review_path = ledger_dir / f"{summary.sprint_id}_OPERATOR_REVIEW.md"
    verdict_lookup = {v.pool_task_id: v for v in summary.review_verdicts}

    task_rows = []
    for result in summary.task_results:
        verdict = verdict_lookup.get(result.pool_task_id)
        task_rows.append(
            "| {task_num} | {agent} | {exec_status} | {review_verdict} | {quality:.1f} | {promotion} |".format(
                task_num=result.task_num,
                agent=result.agent_name,
                exec_status=result.status,
                review_verdict=verdict.verdict if verdict else "missing_review",
                quality=verdict.quality_score if verdict else 0.0,
                promotion=_classify_promotion_status(result, verdict),
            )
        )

    promotion_metrics = merged_metrics["promotion_metrics"]
    review_metrics = merged_metrics["review_metrics"]
    report = f"""# Operator Review: {summary.pipeline_name}

**Sprint ID**: `{summary.sprint_id}`
**Pipeline ID**: `{summary.pipeline_id}`
**Status**: {summary.status.upper()}
**Generated At**: {datetime.now().isoformat()}

## Merged Metrics

| Metric | Value |
|--------|-------|
| Completion Rate | {summary.completion_rate:.1%} |
| Average Quality | {summary.average_quality_score:.1f} |
| Composite Score | {summary.composite_score:.1f} |
| Accepted | {review_metrics["verdict_counts"].get("accepted", 0)} |
| Accepted With Notes | {review_metrics["verdict_counts"].get("accepted_with_notes", 0)} |
| Rejected | {review_metrics["verdict_counts"].get("rejected", 0)} |
| Promotion Ready | {promotion_metrics["promotion_ready"]} |
| Manual Review Required | {promotion_metrics["manual_review_required"]} |
| Blocked | {promotion_metrics["blocked"]} |

## Review Queue

| Task # | Agent | Execution | Review | Quality | Promotion |
|--------|-------|-----------|--------|---------|-----------|
{chr(10).join(task_rows)}

## Promotion Guidance

- `promotion_ready`: completed task with accepted review; evidence package is ready for operator promotion.
- `manual_review_required`: completed task accepted with notes; operator review required before promotion.
- `blocked`: task failed, was rejected, or is missing review evidence.

## Evidence Artifacts

- Summary Report: `{summary.summary_report_path}`
- Merged Metrics: `{summary.merged_metrics_path}`
- Promotion Evidence: `{summary.promotion_evidence_path}`
- Dispatch Report: `{summary.dispatch_report_path}`
"""

    review_path.write_text(report, encoding="utf-8")
    logger.info(f"Operator review written: {review_path}")
    return review_path


def _write_json_artifact(
    sprint_id: str,
    suffix: str,
    payload: dict[str, Any],
    config: HardenedPipelineConfig,
) -> Path:
    """Write a JSON artifact into the configured ledger directory."""
    ledger_dir = Path(config.ledger_output_dir)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = ledger_dir / f"{sprint_id}_{suffix}.json"
    artifact_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    logger.info(f"{suffix} artifact written: {artifact_path}")
    return artifact_path


def _classify_promotion_status(
    result: TaskResult,
    verdict: ReviewVerdict | None,
) -> str:
    """Classify operator promotion readiness from execution + review evidence."""
    if result.status != "completed" or verdict is None:
        return "blocked"
    if verdict.verdict == "accepted":
        return "promotion_ready"
    if verdict.verdict == "accepted_with_notes":
        return "manual_review_required"
    return "blocked"


def _promotion_action_for_status(status: str) -> str:
    """Map promotion status to the next operator action."""
    if status == "promotion_ready":
        return "promote"
    if status == "manual_review_required":
        return "review_then_promote"
    return "hold"


# ════════════════════════════════════════════════════════════
# EVENT EMISSION
# ════════════════════════════════════════════════════════════


def _emit_completion_event(summary: SprintSummary) -> None:
    """Emit sprint_complete event via EventRouter (best-effort)."""
    try:
        router_path = (
            Path(__file__).resolve().parent.parent
            / "ai-ml"
            / "agent_builder"
            / "event_router.py"
        )
        if not router_path.exists():
            raise ImportError("EventRouter module path not found")
        spec = importlib.util.spec_from_file_location(
            "hep_event_router",
            router_path,
        )
        if spec is None or spec.loader is None:
            raise ImportError("EventRouter module spec unavailable")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        EventRouter = getattr(module, "EventRouter")

        router = EventRouter()
        router.emit("sprint_complete", {
            "pipeline_id": summary.pipeline_id,
            "sprint_id": summary.sprint_id,
            "pipeline_name": summary.pipeline_name,
            "status": summary.status,
            "grade": summary.sprint_grade,
            "composite_score": summary.composite_score,
            "tasks_completed": summary.tasks_completed,
            "tasks_failed": summary.tasks_failed,
            "completion_rate": summary.completion_rate,
            "actual_duration_hours": summary.actual_duration_hours,
        })
        logger.info(f"Emitted sprint_complete event for {summary.sprint_id}")
    except ImportError:
        logger.debug("EventRouter not available, skipping event emission")
    except (AttributeError, OSError, ValueError) as e:
        logger.warning(f"Failed to emit sprint_complete event: {e}")


# ════════════════════════════════════════════════════════════
# SPRINT STATUS UPDATE
# ════════════════════════════════════════════════════════════


def _update_sprint_status(
    sprints_dir: Path,
    sprint_id: str,
    status: str,
    summary: SprintSummary,
) -> None:
    """Update sprint JSON with final status and summary metrics."""
    sprint_file = sprints_dir / f"{sprint_id}.json"
    if not sprint_file.exists():
        return

    data = json.loads(sprint_file.read_text(encoding="utf-8"))
    data["status"] = status
    data["completedAt"] = datetime.now().isoformat()
    data["updatedAt"] = datetime.now().isoformat()
    data["summary"] = {
        "grade": summary.sprint_grade,
        "composite_score": summary.composite_score,
        "tasks_completed": summary.tasks_completed,
        "tasks_failed": summary.tasks_failed,
        "completion_rate": summary.completion_rate,
        "actual_duration_hours": summary.actual_duration_hours,
    }

    sprint_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════


def _result_from_dict(d: dict[str, Any]) -> TaskResult:
    """Reconstruct TaskResult from dict."""
    return TaskResult(
        pool_task_id=d["pool_task_id"],
        task_num=d.get("task_num", ""),
        agent_name=d.get("agent_name", ""),
        status=d.get("status", "failed"),
        output=d.get("output", ""),
        artifacts=d.get("artifacts", []),
        files_changed=d.get("files_changed", []),
        tests_written=d.get("tests_written", 0),
        tests_passed=d.get("tests_passed", 0),
        tests_failed=d.get("tests_failed", 0),
        wall_clock_seconds=d.get("wall_clock_seconds", 0.0),
        retry_count=d.get("retry_count", 0),
        error_message=d.get("error_message"),
        completed_at=d.get("completed_at", ""),
    )


def _verdict_from_dict(d: dict[str, Any]) -> ReviewVerdict:
    """Reconstruct ReviewVerdict from dict."""
    return ReviewVerdict(
        pool_task_id=d["pool_task_id"],
        task_num=d.get("task_num", ""),
        agent_name=d.get("agent_name", ""),
        verdict=d.get("verdict", "rejected"),
        quality_score=d.get("quality_score", 0.0),
        score_breakdown=d.get("score_breakdown", {}),
        feedback=d.get("feedback", ""),
        reviewed_at=d.get("reviewed_at", ""),
        review_agent=d.get("review_agent", "spec-judge"),
    )


def _summary_to_dict(s: SprintSummary) -> dict[str, Any]:
    """Serialize SprintSummary (without nested dataclass lists)."""
    return {
        "pipeline_id": s.pipeline_id,
        "sprint_id": s.sprint_id,
        "pipeline_name": s.pipeline_name,
        "status": s.status,
        "total_tasks": s.total_tasks,
        "tasks_completed": s.tasks_completed,
        "tasks_failed": s.tasks_failed,
        "tasks_rejected_then_accepted": s.tasks_rejected_then_accepted,
        "completion_rate": s.completion_rate,
        "average_quality_score": s.average_quality_score,
        "sprint_grade": s.sprint_grade,
        "composite_score": s.composite_score,
        "pipeline_started_at": s.pipeline_started_at,
        "pipeline_completed_at": s.pipeline_completed_at,
        "total_duration_seconds": s.total_duration_seconds,
        "estimated_duration_hours": s.estimated_duration_hours,
        "actual_duration_hours": s.actual_duration_hours,
        "schedule_accuracy": s.schedule_accuracy,
        "agent_scores": s.agent_scores,
        "summary_report_path": s.summary_report_path,
        "dispatch_report_path": s.dispatch_report_path,
        "merged_metrics_path": s.merged_metrics_path,
        "operator_review_path": s.operator_review_path,
        "promotion_evidence_path": s.promotion_evidence_path,
    }


def _config_from_dict(d: dict[str, Any] | None) -> HardenedPipelineConfig:
    """Reconstruct config from dict or return defaults."""
    if not d:
        return get_default_config()
    return HardenedPipelineConfig(**d)
