"""
Hardened Pipeline -- Stage 5: Review Gate

Temporal activity that evaluates completed task results using
the Agent Scoring Algorithm v1 (5 quality dimensions).

Scoring Dimensions (from scoring/AGENT_SCORING_ALGORITHM_V1.md):
- test_pass_rate     (25%): tests_passed / (tests_passed + tests_failed)
- zero_regressions   (25%): 100 if no regressions, 0 if regressions detected
- code_review        (20%): Structural quality heuristics
- commit_compliance  (15%): Files changed within declared scope
- deliverable_compl  (15%): Non-empty output + artifacts present

Verdict thresholds (from pipeline_config.py):
- accepted:            score >= review_accept_threshold (60)
- accepted_with_notes: score >= review_accept_with_notes_threshold (40)
- rejected:            score < 40

Safety valve: After max_review_rejections (2), force-accept to prevent
infinite rejection loops.

Integration points:
- Scoring algorithm: scoring/AGENT_SCORING_ALGORITHM_V1.md
- Grade computation: pipeline_types.compute_grade()
- Pool task updates: writes review results to pool task JSON
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from temporalio import activity

from .pipeline_config import HardenedPipelineConfig, get_default_config
from .pipeline_types import ReviewVerdict, TaskResult

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
# REVIEW GATE ACTIVITY
# ════════════════════════════════════════════════════════════


@activity.defn
async def review_task_result(
    task_result_dict: dict[str, Any],
    task_data_dict: dict[str, Any],
    rejection_count: int = 0,
    config_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Review a completed task result and produce a verdict.

    Args:
        task_result_dict: Serialized TaskResult from Stage 4.
        task_data_dict: Original pool task data (for scope validation).
        rejection_count: Number of prior rejections for this task.
        config_dict: Optional serialized HardenedPipelineConfig.

    Returns:
        Serialized ReviewVerdict.
    """
    config = _config_from_dict(config_dict)
    result = _result_from_dict(task_result_dict)

    # If review is disabled, auto-accept
    if not config.review_enabled:
        logger.info(
            f"Review disabled: auto-accepting {result.pool_task_id}"
        )
        verdict = ReviewVerdict(
            pool_task_id=result.pool_task_id,
            task_num=result.task_num,
            agent_name=result.agent_name,
            verdict="accepted",
            quality_score=75.0,
            score_breakdown={"note": "Review disabled"},
            feedback="Auto-accepted (review disabled in config)",
            reviewed_at=datetime.now().isoformat(),
        )
        return _verdict_to_dict(verdict)

    # If task failed, auto-reject (no scoring needed)
    if result.status == "failed":
        logger.info(f"Task {result.pool_task_id} failed: auto-rejecting")
        verdict = ReviewVerdict(
            pool_task_id=result.pool_task_id,
            task_num=result.task_num,
            agent_name=result.agent_name,
            verdict="rejected",
            quality_score=0.0,
            score_breakdown={"status": "task_failed"},
            feedback=f"Task execution failed: {result.error_message}",
            reviewed_at=datetime.now().isoformat(),
        )
        return _verdict_to_dict(verdict)

    # ── Score the result ───────────────────────────────────
    score, breakdown = _score_task_result(result, task_data_dict)

    # ── Determine verdict ──────────────────────────────────
    if rejection_count >= config.max_review_rejections:
        # Safety valve: force-accept after max rejections
        verdict_str = "accepted_with_notes"
        feedback = (
            f"Force-accepted after {rejection_count} rejections "
            f"(safety valve). Quality score: {score:.1f}"
        )
        logger.warning(
            f"Safety valve: force-accepting {result.pool_task_id} "
            f"after {rejection_count} rejections (score: {score:.1f})"
        )
    elif score >= config.review_accept_threshold:
        verdict_str = "accepted"
        feedback = f"Quality score {score:.1f} meets threshold ({config.review_accept_threshold})"
    elif score >= config.review_accept_with_notes_threshold:
        verdict_str = "accepted_with_notes"
        feedback = _generate_improvement_notes(breakdown, config)
    else:
        verdict_str = "rejected"
        feedback = _generate_rejection_feedback(breakdown, config)

    verdict = ReviewVerdict(
        pool_task_id=result.pool_task_id,
        task_num=result.task_num,
        agent_name=result.agent_name,
        verdict=verdict_str,
        quality_score=round(score, 1),
        score_breakdown=breakdown,
        feedback=feedback,
        reviewed_at=datetime.now().isoformat(),
    )

    # ── Update pool task with review results ───────────────
    a2a_data = Path(config.a2a_data_dir)
    _write_review_to_pool_task(
        a2a_data / "pool-tasks", result.pool_task_id, verdict
    )

    logger.info(
        f"Review {result.pool_task_id}: {verdict_str} "
        f"(score: {score:.1f}, agent: {result.agent_name})"
    )

    return _verdict_to_dict(verdict)


# ════════════════════════════════════════════════════════════
# SCORING ENGINE (Agent Scoring Algorithm v1)
# ════════════════════════════════════════════════════════════

# Dimension weights from AGENT_SCORING_ALGORITHM_V1.md
SCORING_WEIGHTS = {
    "test_pass_rate": 0.25,
    "zero_regressions": 0.25,
    "code_review": 0.20,
    "commit_compliance": 0.15,
    "deliverable_completeness": 0.15,
}


def _score_task_result(
    result: TaskResult,
    task_data: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Score a task result using the 5-dimension algorithm.

    Returns (composite_score, breakdown_dict).
    """
    # ── 1. Test Pass Rate (25%) ────────────────────────────
    total_tests = result.tests_passed + result.tests_failed
    if total_tests > 0:
        test_pass_rate = (result.tests_passed / total_tests) * 100
    elif result.tests_written > 0:
        # Tests written but no pass/fail data -- assume passing
        test_pass_rate = 80.0
    else:
        # No tests at all -- neutral score (some tasks don't need tests)
        test_pass_rate = 60.0

    # ── 2. Zero Regressions (25%) ──────────────────────────
    # Heuristic: if tests_failed > 0, possible regression
    if result.tests_failed == 0:
        zero_regressions = 100.0
    else:
        # Scale: 1 failure = 50, 2+ = 25, 5+ = 0
        if result.tests_failed >= 5:
            zero_regressions = 0.0
        elif result.tests_failed >= 2:
            zero_regressions = 25.0
        else:
            zero_regressions = 50.0

    # ── 3. Code Review (20%) ──────────────────────────────
    # Heuristic based on output quality indicators
    code_review = _estimate_code_review_score(result)

    # ── 4. Commit Compliance (15%) ─────────────────────────
    # Did the agent stay within declared file scope?
    declared_scope = set(task_data.get("fileScope", []))
    actual_files = set(result.files_changed)

    if not declared_scope:
        # No scope declared -- any files are fine
        commit_compliance = 80.0
    elif not actual_files:
        # No files changed -- could be OK for analysis tasks
        category = task_data.get("metadata", {}).get("category", "")
        commit_compliance = 80.0 if category in ("analysis", "review") else 40.0
    else:
        # Score based on overlap
        in_scope = actual_files & declared_scope
        out_of_scope = actual_files - declared_scope
        if out_of_scope:
            # Penalty for files outside scope
            ratio = len(in_scope) / len(actual_files) if actual_files else 0
            commit_compliance = ratio * 100
        else:
            commit_compliance = 100.0

    # ── 5. Deliverable Completeness (15%) ──────────────────
    deliverable_score = 0.0
    # Has non-empty output?
    if result.output and len(result.output) > 10:
        deliverable_score += 40.0
    # Has artifacts?
    if result.artifacts:
        deliverable_score += 30.0
    # Has files changed?
    if result.files_changed:
        deliverable_score += 30.0
    # Cap at 100
    deliverable_score = min(100.0, deliverable_score)

    # ── Composite Score ────────────────────────────────────
    breakdown = {
        "test_pass_rate": round(test_pass_rate, 1),
        "zero_regressions": round(zero_regressions, 1),
        "code_review": round(code_review, 1),
        "commit_compliance": round(commit_compliance, 1),
        "deliverable_completeness": round(deliverable_score, 1),
    }

    composite = sum(
        breakdown[dim] * SCORING_WEIGHTS[dim]
        for dim in SCORING_WEIGHTS
    )

    return round(composite, 1), breakdown


def _estimate_code_review_score(result: TaskResult) -> float:
    """Estimate code review quality from available signals.

    In a full implementation, this would invoke spec-judge.
    For the automated pipeline, we use heuristics:
    - Has output (agent reported what it did): +30
    - Has files changed (actually produced code): +30
    - Tests written (showed testing discipline): +20
    - No errors (clean execution): +20
    """
    score = 0.0

    if result.output and len(result.output) > 50:
        score += 30.0
    elif result.output:
        score += 15.0

    if result.files_changed:
        score += 30.0

    if result.tests_written > 0:
        score += 20.0

    if not result.error_message:
        score += 20.0

    return min(100.0, score)


# ════════════════════════════════════════════════════════════
# FEEDBACK GENERATION
# ════════════════════════════════════════════════════════════


def _generate_improvement_notes(
    breakdown: dict[str, float],
    config: HardenedPipelineConfig,
) -> str:
    """Generate improvement notes for accepted_with_notes verdict."""
    notes = ["Accepted with notes. Areas for improvement:"]

    weak_dims = [
        (dim, score) for dim, score in breakdown.items()
        if score < 60.0
    ]
    weak_dims.sort(key=lambda x: x[1])

    for dim, score in weak_dims:
        label = dim.replace("_", " ").title()
        notes.append(f"- {label}: {score:.0f}/100")

    if not weak_dims:
        notes.append("- Minor quality concerns (score below accept threshold)")

    return "\n".join(notes)


def _generate_rejection_feedback(
    breakdown: dict[str, float],
    config: HardenedPipelineConfig,
) -> str:
    """Generate feedback for rejected verdict with actionable items."""
    feedback = [
        f"Rejected (below minimum threshold of "
        f"{config.review_accept_with_notes_threshold}). "
        "Issues to address:"
    ]

    for dim, score in sorted(breakdown.items(), key=lambda x: x[1]):
        if score < 50.0:
            label = dim.replace("_", " ").title()
            feedback.append(f"- {label}: {score:.0f}/100 (CRITICAL)")
        elif score < 70.0:
            label = dim.replace("_", " ").title()
            feedback.append(f"- {label}: {score:.0f}/100 (needs work)")

    return "\n".join(feedback)


# ════════════════════════════════════════════════════════════
# POOL TASK UPDATES
# ════════════════════════════════════════════════════════════


def _write_review_to_pool_task(
    pool_tasks_dir: Path,
    task_id: str,
    verdict: ReviewVerdict,
) -> None:
    """Write review verdict to the pool task JSON."""
    task_file = pool_tasks_dir / f"{task_id}.json"
    if not task_file.exists():
        return

    data = json.loads(task_file.read_text(encoding="utf-8"))
    data["review"] = {
        "verdict": verdict.verdict,
        "quality_score": verdict.quality_score,
        "score_breakdown": verdict.score_breakdown,
        "feedback": verdict.feedback,
        "reviewed_at": verdict.reviewed_at,
        "review_agent": verdict.review_agent,
    }
    data["updatedAt"] = datetime.now().isoformat()

    # Update status based on verdict
    if verdict.verdict == "rejected":
        data["status"] = "rejected"
    elif verdict.verdict in ("accepted", "accepted_with_notes"):
        data["status"] = "reviewed"

    task_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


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


def _verdict_to_dict(v: ReviewVerdict) -> dict[str, Any]:
    """Serialize ReviewVerdict to dict."""
    return {
        "pool_task_id": v.pool_task_id,
        "task_num": v.task_num,
        "agent_name": v.agent_name,
        "verdict": v.verdict,
        "quality_score": v.quality_score,
        "score_breakdown": v.score_breakdown,
        "feedback": v.feedback,
        "reviewed_at": v.reviewed_at,
        "review_agent": v.review_agent,
    }


def _config_from_dict(d: dict[str, Any] | None) -> HardenedPipelineConfig:
    """Reconstruct config from dict or return defaults."""
    if not d:
        return get_default_config()
    return HardenedPipelineConfig(**d)
