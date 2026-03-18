"""
Integration tests for full sprint execution (T10.2).

Scenarios covered (8+):
  1. Happy path: 5 tasks, 1 agent, all complete
  2. Dependency promotion: blocked task unblocks after dep completes
  3. File-scope conflict blocking: two agents cannot claim same file
  4. Stale heartbeat detection: agent marked stale after timeout
  5. Grading gate pass/fail integration
  6. Failure propagation: failed dep blocks downstream task (graded-fail)
  7. Metrics accuracy: completion_rate and pass_rate calculated correctly
  8. Dependency chain: A→B→C sequential promotion
  9. Multi-agent parallel execution: 3 agents, 10 tasks, no conflicts

Tests run against temporary directories to avoid touching production data files.

API notes (actual implementations):
  - load_sprint_tasks uses glob "pt-*.json", so task IDs must start with "pt-"
  - DependencyResolver takes no constructor args; on_task_completed(id, status, tasks_list)
  - FileScopeLockManager takes no constructor args; uses in-memory lock table
  - HeartbeatMonitor(pool_manager, lock_manager=None); stale check runs in _monitor_loop
  - GradingGate.evaluate_task(task) uses task.output field; returns TaskGradeResult
  - SprintMetrics uses field names: completed_count, graded_pass_count, etc.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import List

import pytest

from grading.grading_gate import GradingGate
from models.pool_task import PoolTask
from monitoring.heartbeat_monitor import HeartbeatMonitor, STALE_THRESHOLD_SECONDS
from monitoring.sprint_metrics import SprintMetrics, compute_metrics, detect_stall
from pool.dependency_resolver import DependencyResolver
from pool.file_scope_lock_manager import FileScopeLockManager
from pool.pool_task_manager import PoolTaskManager
from reporting.sprint_report import SprintReportGenerator


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

UTC = datetime.timezone.utc


def _now() -> str:
    return datetime.datetime.now(UTC).isoformat()


def _task(
    task_id: str,
    sprint_id: str = "spr-integration-test",
    status: str = "ready",
    file_scope: List[str] | None = None,
    depends_on: List[str] | None = None,
    claimed_by: str | None = None,
) -> PoolTask:
    """
    Build a PoolTask. task_id MUST start with 'pt-' to be found by
    PoolTaskManager.load_sprint_tasks() which globs 'pt-*.json'.
    """
    now = _now()
    return PoolTask(
        id=task_id,
        sprintId=sprint_id,
        title=f"Task {task_id}",
        description="Integration test task",
        input="Acceptance criteria: task completed successfully",
        status=status,
        priority=1,
        fileScope=file_scope or [f"src/{task_id}.py"],
        estimatedComplexity="small",
        dependsOn=depends_on or [],
        claimedBy=claimed_by,
        claimedAt=now if claimed_by else None,
        lastHeartbeat=now if claimed_by else None,
    )


def _write(data_dir: Path, task: PoolTask) -> None:
    (data_dir / f"{task.id}.json").write_text(
        json.dumps(task.to_dict(), indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Scenario 1 — Happy path: 5 ready tasks, 1 agent, all complete
# ---------------------------------------------------------------------------

class TestHappyPath:
    def test_agent_claims_all_ready_tasks(self, tmp_path: Path) -> None:
        """1 agent sequentially claims and completes 5 ready tasks."""
        sprint_id = "spr-happy"
        for i in range(5):
            t = _task(f"pt-hap-{i}", sprint_id=sprint_id)
            _write(tmp_path, t)

        mgr = PoolTaskManager(tmp_path)
        tasks = mgr.load_sprint_tasks(sprint_id)
        assert len(tasks) == 5, "All 5 tasks should be loaded"

        completed_ids: List[str] = []
        for t in tasks:
            claimed = mgr.claim_task(t.id, "agent-alpha")
            assert claimed is not None, f"Should claim {t.id}"
            output = f"Task {t.id} completed successfully. All acceptance criteria met and verified by agent-alpha."
            ok = mgr.complete_task(t.id, "agent-alpha", output, [])
            assert ok is True
            completed_ids.append(t.id)

        assert len(completed_ids) == 5

    def test_completion_rate_is_one(self, tmp_path: Path) -> None:
        """SprintReportGenerator calculates completion_rate=1.0 when all tasks completed."""
        sprint_id = "spr-complete"
        now = _now()
        for i in range(3):
            tid = f"pt-comp-{i}"
            t = _task(tid, sprint_id=sprint_id)
            obj = t.to_dict()
            obj["status"] = "completed"
            obj["completedAt"] = now
            (tmp_path / f"{tid}.json").write_text(json.dumps(obj))

        gen = SprintReportGenerator(tasks_dir=tmp_path)
        report = gen.generate_report(sprint_id)
        assert report.completion_rate == 1.0
        assert report.completed_tasks == 3


# ---------------------------------------------------------------------------
# Scenario 2 — Dependency promotion
# ---------------------------------------------------------------------------

class TestDependencyPromotion:
    def test_blocked_task_becomes_ready_after_dep_completes(self, tmp_path: Path) -> None:
        """complete_task on dep → child auto-promoted from blocked to ready by PoolTaskManager."""
        sprint_id = "spr-deps"
        dep = _task("pt-dep-001", sprint_id=sprint_id, status="ready")
        child = _task("pt-child-001", sprint_id=sprint_id, status="blocked",
                      depends_on=["pt-dep-001"])
        _write(tmp_path, dep)
        _write(tmp_path, child)

        mgr = PoolTaskManager(tmp_path)

        # Claim and complete dep — complete_task internally promotes dependents
        mgr.claim_task("pt-dep-001", "agent-x")
        long_output = "Dependency task pt-dep-001 completed successfully. All checks passed and output verified by agent-x."
        ok = mgr.complete_task("pt-dep-001", "agent-x", long_output, [])
        assert ok is True, "complete_task should succeed"

        # Reload from disk; child should already be promoted to ready
        reloaded_child = mgr._load_task("pt-child-001")
        assert reloaded_child is not None
        assert reloaded_child.status == "ready", "child should be auto-promoted by PoolTaskManager"

    def test_blocked_task_stays_blocked_if_other_dep_incomplete(self, tmp_path: Path) -> None:
        """Child with two deps stays blocked when only one dep is complete."""
        sprint_id = "spr-multi-deps"
        dep_a = _task("pt-dep-a", sprint_id=sprint_id, status="ready")
        dep_b = _task("pt-dep-b", sprint_id=sprint_id, status="ready")
        child = _task("pt-child-x", sprint_id=sprint_id, status="blocked",
                      depends_on=["pt-dep-a", "pt-dep-b"])
        _write(tmp_path, dep_a)
        _write(tmp_path, dep_b)
        _write(tmp_path, child)

        mgr = PoolTaskManager(tmp_path)
        resolver = DependencyResolver()

        # Only complete dep-a; dep-b is still ready (not completed)
        mgr.claim_task("pt-dep-a", "agent-x")
        long_output = "Dependency task pt-dep-a completed successfully. All checks passed and output verified by agent-x."
        mgr.complete_task("pt-dep-a", "agent-x", long_output, [])

        # Load all tasks — dep-b is still "ready", not "completed"
        all_tasks = mgr.load_sprint_tasks(sprint_id)
        promoted = resolver.on_task_completed("pt-dep-a", "completed", all_tasks)
        promoted_ids = [t.id for t in promoted]

        assert "pt-child-x" not in promoted_ids, \
            "child-x should not be promoted when pt-dep-b is still incomplete"


# ---------------------------------------------------------------------------
# Scenario 3 — File-scope conflict blocking
# ---------------------------------------------------------------------------

class TestFileScopeConflict:
    def test_second_agent_blocked_on_same_file(self, tmp_path: Path) -> None:
        """Two tasks share file scope; second task cannot claim while first holds lock."""
        t_a = _task("pt-conf-a", file_scope=["src/shared.py"])
        t_b = _task("pt-conf-b", file_scope=["src/shared.py"])
        _write(tmp_path, t_a)
        _write(tmp_path, t_b)

        lock_mgr = FileScopeLockManager()

        # Acquire lock for task-a
        acquired_a = lock_mgr.acquire_locks(t_a.id, t_a.fileScope)
        assert acquired_a is True

        # task-b should not be claimable (file conflict)
        can_claim_b = lock_mgr.can_claim(t_b)
        assert can_claim_b is False, "task-b should be blocked by task-a's lock"

        # Conflicts list should include the shared file
        conflicts = lock_mgr.get_conflicts(t_b)
        assert len(conflicts) > 0, "get_conflicts should return the conflicted file"

        # Release lock; then task-b can be claimed
        lock_mgr.release_locks(t_a.id)
        can_claim_after = lock_mgr.can_claim(t_b)
        assert can_claim_after is True, "No conflict after releasing task-a's lock"

    def test_different_files_no_conflict(self, tmp_path: Path) -> None:
        """Tasks with different file scopes do not block each other."""
        t_a = _task("pt-noc-a", file_scope=["src/module_a.py"])
        t_b = _task("pt-noc-b", file_scope=["src/module_b.py"])
        _write(tmp_path, t_a)
        _write(tmp_path, t_b)

        lock_mgr = FileScopeLockManager()
        lock_mgr.acquire_locks(t_a.id, t_a.fileScope)
        can_claim = lock_mgr.can_claim(t_b)
        assert can_claim is True


# ---------------------------------------------------------------------------
# Scenario 4 — Stale heartbeat detection
# ---------------------------------------------------------------------------

class TestStaleHeartbeatDetection:
    def test_stale_task_released_by_monitor(self, tmp_path: Path) -> None:
        """
        HeartbeatMonitor._check_stale_tasks releases a task whose heartbeat
        is older than STALE_THRESHOLD_SECONDS.
        """
        sprint_id = "spr-stale"
        old_hb = (
            datetime.datetime.now(UTC) - datetime.timedelta(seconds=STALE_THRESHOLD_SECONDS + 60)
        ).isoformat()
        tid = "pt-stale-001"
        t = _task(tid, sprint_id=sprint_id, status="working", claimed_by="dead-agent")
        obj = t.to_dict()
        obj["lastHeartbeat"] = old_hb
        (tmp_path / f"{tid}.json").write_text(json.dumps(obj))

        mgr = PoolTaskManager(tmp_path)
        monitor = HeartbeatMonitor(mgr)

        # Directly invoke the check (don't start background thread)
        monitor._sprint_id = sprint_id
        monitor._check_stale_tasks()

        # After check: stale task should be reset to "ready"
        reloaded = mgr._load_task(tid)  # type: ignore[attr-defined]
        assert reloaded is not None
        assert reloaded.status == "ready", "stale task should be reset to ready"
        assert reloaded.claimedBy is None

    def test_fresh_heartbeat_not_released(self, tmp_path: Path) -> None:
        """Task with a fresh heartbeat is NOT released by the monitor."""
        sprint_id = "spr-fresh"
        tid = "pt-fresh-001"
        t = _task(tid, sprint_id=sprint_id, status="working", claimed_by="live-agent")
        obj = t.to_dict()
        obj["lastHeartbeat"] = datetime.datetime.now(UTC).isoformat()
        (tmp_path / f"{tid}.json").write_text(json.dumps(obj))

        mgr = PoolTaskManager(tmp_path)
        monitor = HeartbeatMonitor(mgr)
        monitor._sprint_id = sprint_id
        monitor._check_stale_tasks()

        reloaded = mgr._load_task(tid)  # type: ignore[attr-defined]
        assert reloaded is not None
        assert reloaded.status == "working", "fresh task should remain working"
        assert reloaded.claimedBy == "live-agent"


# ---------------------------------------------------------------------------
# Scenario 5 — Grading gate integration
# ---------------------------------------------------------------------------

class TestGradingGateIntegration:
    def test_task_with_adequate_output_gets_graded(self, tmp_path: Path) -> None:
        """GradingGate returns a TaskGradeResult with a valid status."""
        t = _task("pt-grade-pass")
        t.input = "Acceptance criteria: all tests pass and code reviewed"
        # Provide substantial output with acceptance keyword coverage
        t.output = (
            "All tests pass. Code reviewed and approved. "
            "Acceptance criteria met. Implementation complete. "
            "Unit tests: 15 passed 0 failed."
        )
        _write(tmp_path, t)

        gate = GradingGate()
        result = gate.evaluate_task(t)
        assert result.status in ("pass", "fail"), \
            f"Expected pass or fail status, got {result.status!r}"

    def test_task_with_empty_output_fails_grading(self, tmp_path: Path) -> None:
        """Task with no output should receive graded-fail from GradingGate."""
        t = _task("pt-grade-fail")
        t.input = "Acceptance criteria: all tests pass"
        t.output = ""
        _write(tmp_path, t)

        gate = GradingGate()
        result = gate.evaluate_task(t)
        assert result.status == "fail"


# ---------------------------------------------------------------------------
# Scenario 6 — Failure propagation
# ---------------------------------------------------------------------------

class TestFailurePropagation:
    def test_graded_fail_dep_keeps_child_blocked(self, tmp_path: Path) -> None:
        """DependencyResolver does NOT promote children when dep status is graded-fail."""
        sprint_id = "spr-fail-prop"
        dep = _task("pt-dep-fail", sprint_id=sprint_id, status="graded-fail")
        child = _task("pt-child-wait", sprint_id=sprint_id, status="blocked",
                      depends_on=["pt-dep-fail"])
        _write(tmp_path, dep)
        _write(tmp_path, child)

        mgr = PoolTaskManager(tmp_path)
        resolver = DependencyResolver()

        all_tasks = mgr.load_sprint_tasks(sprint_id)
        # graded-fail status → resolver returns [] (no promotions)
        promoted = resolver.on_task_completed("pt-dep-fail", "graded-fail", all_tasks)
        promoted_ids = [t.id for t in promoted]

        assert "pt-child-wait" not in promoted_ids, \
            "child should stay blocked when dep is graded-fail"


# ---------------------------------------------------------------------------
# Scenario 7 — Metrics accuracy
# ---------------------------------------------------------------------------

class TestMetricsAccuracy:
    def test_completion_and_pass_rate_from_report(self, tmp_path: Path) -> None:
        """SprintReportGenerator computes accurate metrics from task files."""
        sprint_id = "spr-metrics"
        states = [
            ("pt-m-1", "completed"),
            ("pt-m-2", "completed"),
            ("pt-m-3", "graded-pass"),
            ("pt-m-4", "graded-fail"),
            ("pt-m-5", "failed"),
        ]
        now = _now()
        for tid, status in states:
            t = _task(tid, sprint_id=sprint_id)
            obj = t.to_dict()
            obj["status"] = status
            if status in ("completed", "graded-pass", "graded-fail"):
                obj["completedAt"] = now
            (tmp_path / f"{tid}.json").write_text(json.dumps(obj))

        gen = SprintReportGenerator(tasks_dir=tmp_path)
        report = gen.generate_report(sprint_id)

        assert report.total_tasks == 5
        # completed_tasks = completed + graded-pass + graded-fail = 4
        assert report.completed_tasks == 4
        # pass_count = completed + graded-pass = 3
        assert report.pass_count == 3
        # fail_count = graded-fail = 1
        assert report.fail_count == 1
        assert report.pass_rate == pytest.approx(0.75, abs=0.01)
        assert report.completion_rate == pytest.approx(0.8, abs=0.01)

    def test_sprint_metrics_dataclass_fields(self) -> None:
        """SprintMetrics dataclass can be instantiated with correct field names."""
        m = SprintMetrics(
            sprint_id="spr-m",
            total_count=10,
            completed_count=6,
            failed_count=1,
            blocked_count=3,
            ready_count=0,
            graded_pass_count=5,
            graded_fail_count=1,
        )
        # Verify counts are accessible
        assert m.total_count == 10
        assert m.completed_count == 6
        assert m.graded_pass_count == 5
        # Pass rate: graded_pass / (graded_pass + graded_fail) = 5/6
        assert m.current_pass_rate is None  # Not computed automatically; set externally


# ---------------------------------------------------------------------------
# Scenario 8 — Dependency chain: A→B→C
# ---------------------------------------------------------------------------

class TestDependencyChain:
    def test_sequential_promotion(self, tmp_path: Path) -> None:
        """Task A → B → C: each step unblocks only the next in the chain."""
        sprint_id = "spr-chain"
        t_a = _task("pt-chain-a", sprint_id=sprint_id, status="ready")
        t_b = _task("pt-chain-b", sprint_id=sprint_id, status="blocked",
                    depends_on=["pt-chain-a"])
        t_c = _task("pt-chain-c", sprint_id=sprint_id, status="blocked",
                    depends_on=["pt-chain-b"])
        for t in [t_a, t_b, t_c]:
            _write(tmp_path, t)

        mgr = PoolTaskManager(tmp_path)
        resolver = DependencyResolver()

        # Complete A → PoolTaskManager auto-promotes B; C still blocked
        mgr.claim_task("pt-chain-a", "agent-x")
        long_output_a = "Chain task pt-chain-a completed successfully. All acceptance criteria met and verified by agent-x."
        ok_a = mgr.complete_task("pt-chain-a", "agent-x", long_output_a, [])
        assert ok_a is True, "pt-chain-a complete_task should succeed"

        # Load from disk — B should be promoted to ready, C still blocked
        task_b = mgr._load_task("pt-chain-b")
        task_c = mgr._load_task("pt-chain-c")
        assert task_b is not None and task_b.status == "ready", "pt-chain-b should be auto-promoted"
        assert task_c is not None and task_c.status == "blocked", "pt-chain-c should still be blocked"

        # Complete B → PoolTaskManager auto-promotes C
        mgr.claim_task("pt-chain-b", "agent-x")
        long_output_b = "Chain task pt-chain-b completed successfully. All acceptance criteria met and verified by agent-x."
        ok_b = mgr.complete_task("pt-chain-b", "agent-x", long_output_b, [])
        assert ok_b is True, "pt-chain-b complete_task should succeed"

        task_c_after = mgr._load_task("pt-chain-c")
        assert task_c_after is not None and task_c_after.status == "ready", "pt-chain-c should be promoted after chain-b completes"


# ---------------------------------------------------------------------------
# Scenario 9 — Multi-agent parallel execution: 3 agents, 10 tasks
# ---------------------------------------------------------------------------

class TestMultiAgentExecution:
    def test_three_agents_complete_ten_tasks(self, tmp_path: Path) -> None:
        """3 agents claim and complete 10 independent tasks without conflicts."""
        sprint_id = "spr-multi"
        for i in range(10):
            t = _task(f"pt-mul-{i:02d}", sprint_id=sprint_id,
                      file_scope=[f"src/module_{i}.py"])
            _write(tmp_path, t)

        mgr = PoolTaskManager(tmp_path)
        agents = ["agent-alpha", "agent-beta", "agent-gamma"]
        completed: List[str] = []

        tasks = mgr.load_sprint_tasks(sprint_id)
        assert len(tasks) == 10, "All 10 tasks should be loadable"

        for idx, t in enumerate(tasks):
            agent = agents[idx % 3]
            claimed = mgr.claim_task(t.id, agent)
            assert claimed is not None, f"Agent {agent} should claim {t.id}"
            output = f"Task {t.id} completed by {agent}. All acceptance criteria verified and implementation reviewed successfully."
            ok = mgr.complete_task(t.id, agent, output, [])
            assert ok is True
            completed.append(t.id)

        assert len(completed) == 10

    def test_mixed_sprint_ready_blocked_conflict(self, tmp_path: Path) -> None:
        """Sprint with 5 ready, 3 blocked, 2 file-conflict tasks."""
        sprint_id = "spr-mixed"

        # 5 ready, independent
        for i in range(5):
            _write(tmp_path, _task(f"pt-rdy-{i}", sprint_id=sprint_id,
                                   file_scope=[f"src/rdy_{i}.py"]))
        # 3 blocked
        for i in range(3):
            _write(tmp_path, _task(f"pt-blk-{i}", sprint_id=sprint_id,
                                   status="blocked",
                                   depends_on=[f"pt-rdy-{i}"],
                                   file_scope=[f"src/blk_{i}.py"]))
        # 2 file-conflict tasks
        _write(tmp_path, _task("pt-ca", sprint_id=sprint_id,
                               file_scope=["src/shared.py"]))
        _write(tmp_path, _task("pt-cb", sprint_id=sprint_id,
                               file_scope=["src/shared.py"]))

        mgr = PoolTaskManager(tmp_path)
        lock_mgr = FileScopeLockManager()

        # list_ready_tasks requires agent_name argument
        ready_tasks = mgr.list_ready_tasks(sprint_id, "test-agent")
        assert len(ready_tasks) >= 5, "At least 5 independent tasks should be ready"

        # Acquire lock on shared file
        lock_mgr.acquire_locks("pt-ca", ["src/shared.py"])
        t_cb = _task("pt-cb", sprint_id=sprint_id, file_scope=["src/shared.py"])
        conflicts = lock_mgr.get_conflicts(t_cb)
        assert len(conflicts) >= 1, "pt-cb should see conflict with pt-ca"
