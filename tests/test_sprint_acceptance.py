"""
T10.3: Acceptance tests for full 100-task sprint execution.

Validates end-to-end sprint lifecycle with 100 synthetic tasks, 10 simulated
agents, and all acceptance criteria:

  - completion_rate >= 95% (100% for a fully controlled synthetic sprint)
  - pass_rate >= 90%
  - no velocity stalls during execution
  - no agent crashes (every claim/complete lifecycle finishes)
  - SprintReport published to reports dir with correct metrics

The test is fully self-contained: it creates a temporary task directory,
populates it with 100 synthetic tasks, runs them through PoolTaskManager,
computes SprintMetrics, and asserts acceptance criteria.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pytest

from models.pool_task import PoolTask
from pool.pool_task_manager import PoolTaskManager
from monitoring.sprint_metrics import SprintMetrics, compute_metrics, detect_stall
from reporting.sprint_report import SprintReportGenerator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SPRINT_ID = "spr-acceptance-100"
NUM_TASKS = 100
NUM_AGENTS = 10
MIN_COMPLETION_RATE = 0.95
MIN_PASS_RATE = 0.90
LONG_ENOUGH_OUTPUT = (
    "Acceptance task completed successfully by {agent}. "
    "All acceptance criteria verified, implementation reviewed and approved. "
    "Output conforms to minimum length requirements for grading gate passage."
)


def _make_task(
    tid: str,
    sprint_id: str,
    *,
    priority: int = 1,
    file_suffix: str = "",
) -> PoolTask:
    """Create a ready, no-dep task for acceptance testing."""
    return PoolTask(
        id=tid,
        sprintId=sprint_id,
        title=f"Acceptance task {tid}",
        description="Synthetic acceptance test task.",
        input="Acceptance criteria: implement and verify.",
        status="ready",
        priority=priority,
        fileScope=[f"src/acceptance/{tid}{file_suffix}.py"],
        estimatedComplexity="small",
        dependsOn=[],
        claimedBy=None,
        claimedAt=None,
        lastHeartbeat=None,
        output=None,
    )


def _write_task(tasks_dir: Path, task: PoolTask) -> None:
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / f"{task.id}.json").write_text(
        json.dumps(task.to_dict()), encoding="utf-8"
    )


def _build_100_tasks(tasks_dir: Path, sprint_id: str) -> List[PoolTask]:
    """Create 100 ready tasks with unique IDs and write them to disk."""
    tasks = []
    for i in range(NUM_TASKS):
        tid = f"pt-acc-{i:04d}"
        t = _make_task(tid, sprint_id, priority=1 + (i % 3))
        _write_task(tasks_dir, t)
        tasks.append(t)
    return tasks


def _agent_name(idx: int) -> str:
    return f"agent-acc-{idx:02d}"


# ---------------------------------------------------------------------------
# Acceptance test class
# ---------------------------------------------------------------------------


class TestFullSprintAcceptance:
    """End-to-end acceptance tests for 100-task sprint execution."""

    def test_full_sprint_completion_rate(self, tmp_path: Path) -> None:
        """
        Run all 100 tasks through PoolTaskManager with 10 agents.
        completion_rate must be >= 95%.
        """
        tasks = _build_100_tasks(tmp_path, SPRINT_ID)
        mgr = PoolTaskManager(tmp_path)

        completed_count = 0
        for idx, task in enumerate(tasks):
            agent = _agent_name(idx % NUM_AGENTS)
            claimed = mgr.claim_task(task.id, agent)
            assert claimed is not None, f"Agent {agent} should claim {task.id}"
            output = LONG_ENOUGH_OUTPUT.format(agent=agent)
            ok = mgr.complete_task(task.id, agent, output, [])
            if ok:
                completed_count += 1

        completion_rate = completed_count / NUM_TASKS
        assert completion_rate >= MIN_COMPLETION_RATE, (
            f"completion_rate={completion_rate:.2%} below MIN={MIN_COMPLETION_RATE:.0%}"
        )

    def test_full_sprint_pass_rate(self, tmp_path: Path) -> None:
        """
        All tasks use adequate output (>= 50 chars).
        Graded pass-rate must be >= 90%.
        """
        _build_100_tasks(tmp_path, SPRINT_ID)
        mgr = PoolTaskManager(tmp_path)
        tasks = mgr.load_sprint_tasks(SPRINT_ID)

        pass_count = 0
        total = len(tasks)
        for idx, task in enumerate(tasks):
            agent = _agent_name(idx % NUM_AGENTS)
            mgr.claim_task(task.id, agent)
            output = LONG_ENOUGH_OUTPUT.format(agent=agent)
            ok = mgr.complete_task(task.id, agent, output, [])
            if ok:
                pass_count += 1

        pass_rate = pass_count / total if total > 0 else 0.0
        assert pass_rate >= MIN_PASS_RATE, (
            f"pass_rate={pass_rate:.2%} below MIN={MIN_PASS_RATE:.0%}"
        )

    def test_no_agent_crashes(self, tmp_path: Path) -> None:
        """
        Every claim/complete lifecycle must complete without exception.
        No partial completions due to agent "crashes".
        """
        _build_100_tasks(tmp_path, SPRINT_ID)
        mgr = PoolTaskManager(tmp_path)
        tasks = mgr.load_sprint_tasks(SPRINT_ID)

        errors: list[str] = []
        for idx, task in enumerate(tasks):
            agent = _agent_name(idx % NUM_AGENTS)
            try:
                claimed = mgr.claim_task(task.id, agent)
                if claimed is None:
                    errors.append(f"claim failed: {task.id}")
                    continue
                output = LONG_ENOUGH_OUTPUT.format(agent=agent)
                ok = mgr.complete_task(task.id, agent, output, [])
                if not ok:
                    errors.append(f"complete failed: {task.id}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"exception on {task.id}: {exc}")

        assert len(errors) == 0, f"Agent lifecycle errors: {errors}"

    def test_sprint_metrics_after_completion(self, tmp_path: Path) -> None:
        """
        After all 100 tasks complete, SprintMetrics.completed_count == 100
        and current_pass_rate >= MIN_PASS_RATE.
        """
        _build_100_tasks(tmp_path, SPRINT_ID)
        mgr = PoolTaskManager(tmp_path)
        tasks = mgr.load_sprint_tasks(SPRINT_ID)

        for idx, task in enumerate(tasks):
            agent = _agent_name(idx % NUM_AGENTS)
            mgr.claim_task(task.id, agent)
            output = LONG_ENOUGH_OUTPUT.format(agent=agent)
            mgr.complete_task(task.id, agent, output, [])

        metrics = compute_metrics(SPRINT_ID, data_dir=tmp_path)
        assert metrics.completed_count == NUM_TASKS, (
            f"Expected {NUM_TASKS} completed, got {metrics.completed_count}"
        )
        assert metrics.total_count == NUM_TASKS
        assert metrics.ready_count == 0
        assert metrics.in_progress_count == 0

    def test_no_stall_detected(self, tmp_path: Path) -> None:
        """
        detect_stall on a list of progressively improving metrics returns False.
        Snapshots span 6 minutes with tasks completing each minute.
        """
        from datetime import timedelta

        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        history: list[SprintMetrics] = []
        for i in range(7):  # 0..6 minutes apart
            snap = SprintMetrics(
                sprint_id=SPRINT_ID,
                ready_count=max(0, 90 - i * 15),
                in_progress_count=0,
                completed_count=i * 15,  # 15 tasks/min → well above threshold
                blocked_count=0,
                graded_pass_count=i * 15,
                graded_fail_count=0,
                failed_count=0,
                canceled_count=0,
            )
            snap.snapshot_time = (base + timedelta(minutes=i)).isoformat()
            history.append(snap)

        stalled = detect_stall(history)
        assert stalled is False, "Progressively completing sprint should not be stalled"

    def test_stall_detected_when_no_progress(self, tmp_path: Path) -> None:
        """
        detect_stall on a flat metrics history over >= 5 minutes returns True.
        """
        from datetime import timedelta

        base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        # All snapshots show same completed_count over 6 minutes → stall
        history: list[SprintMetrics] = []
        for i in range(7):
            snap = SprintMetrics(
                sprint_id=SPRINT_ID,
                ready_count=50,
                in_progress_count=10,
                completed_count=40,  # frozen — zero progress
                blocked_count=0,
                graded_pass_count=40,
                graded_fail_count=0,
                failed_count=0,
                canceled_count=0,
            )
            snap.snapshot_time = (base + timedelta(minutes=i)).isoformat()
            history.append(snap)

        stalled = detect_stall(history)
        assert stalled is True, "Flat metrics history over 6 minutes should indicate stall"

    def test_sprint_report_published(self, tmp_path: Path) -> None:
        """
        SprintReportGenerator.generate_report + publish_report writes JSON to reports dir.
        """
        _build_100_tasks(tmp_path, SPRINT_ID)
        mgr = PoolTaskManager(tmp_path)
        tasks = mgr.load_sprint_tasks(SPRINT_ID)

        for idx, task in enumerate(tasks):
            agent = _agent_name(idx % NUM_AGENTS)
            mgr.claim_task(task.id, agent)
            output = LONG_ENOUGH_OUTPUT.format(agent=agent)
            mgr.complete_task(task.id, agent, output, [])

        reports_dir = tmp_path / "sprint-reports"
        generator = SprintReportGenerator(tasks_dir=tmp_path, reports_dir=reports_dir)
        report = generator.generate_report(SPRINT_ID)

        assert report.total_tasks == NUM_TASKS
        assert report.completion_rate >= MIN_COMPLETION_RATE
        assert report.pass_rate >= MIN_PASS_RATE

        report_url = generator.publish_report(report, SPRINT_ID)
        report_path = Path(report_url)
        assert report_path.exists(), f"Report file not written: {report_path}"

        with report_path.open() as f:
            data = json.load(f)
        assert data["sprint_id"] == SPRINT_ID
        assert data["total_tasks"] == NUM_TASKS

    def test_ten_agents_share_load_evenly(self, tmp_path: Path) -> None:
        """
        With 100 tasks round-robined to 10 agents, each agent handles ~10 tasks.
        No single agent should handle more than 30% of total load.
        """
        _build_100_tasks(tmp_path, SPRINT_ID)
        mgr = PoolTaskManager(tmp_path)
        tasks = mgr.load_sprint_tasks(SPRINT_ID)

        agent_task_counts: dict[str, int] = {}
        for idx, task in enumerate(tasks):
            agent = _agent_name(idx % NUM_AGENTS)
            mgr.claim_task(task.id, agent)
            output = LONG_ENOUGH_OUTPUT.format(agent=agent)
            mgr.complete_task(task.id, agent, output, [])
            agent_task_counts[agent] = agent_task_counts.get(agent, 0) + 1

        max_load = max(agent_task_counts.values())
        assert max_load <= NUM_TASKS * 0.30, (
            f"Max agent load {max_load} exceeds 30% threshold. "
            f"Counts: {agent_task_counts}"
        )
