"""
Unit tests for PoolTaskManager.

T10.1: 15+ tests covering load_sprint_tasks, claim_task, complete_task,
fail_task, update_heartbeat (heartbeat), and list_ready_tasks.

Uses a temporary directory to mock A2A pool JSON files.
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from models.pool_task import PoolTask
from pool.pool_task_manager import PoolTaskManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_task(
    task_id: str,
    sprint_id: str = "spr-test",
    status: str = "ready",
    file_scope: list[str] | None = None,
    claimed_by: str | None = None,
    depends_on: list[str] | None = None,
    retry_count: int = 0,
) -> PoolTask:
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return PoolTask(
        id=task_id,
        sprintId=sprint_id,
        title=f"Test task {task_id}",
        description="Test description",
        input="Acceptance criteria: task done",
        status=status,
        priority=1,
        fileScope=file_scope or [f"src/{task_id}.py"],
        estimatedComplexity="small",
        dependsOn=depends_on or [],
        claimedBy=claimed_by,
        claimedAt=now if claimed_by else None,
        lastHeartbeat=now if claimed_by else None,
        retryCount=retry_count,
    )


def _write_task(data_dir: Path, task: PoolTask) -> None:
    (data_dir / f"{task.id}.json").write_text(
        json.dumps(task.to_dict(), indent=2), encoding="utf-8"
    )


@pytest.fixture
def tmp_data(tmp_path: Path) -> Path:
    """Return a temporary directory used as the A2A pool data directory."""
    return tmp_path


@pytest.fixture
def mgr(tmp_data: Path) -> PoolTaskManager:
    return PoolTaskManager(tmp_data)


# ---------------------------------------------------------------------------
# load_sprint_tasks
# ---------------------------------------------------------------------------

class TestLoadSprintTasks:
    def test_returns_only_matching_sprint(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        t1 = _make_task("pt-001", sprint_id="spr-A")
        t2 = _make_task("pt-002", sprint_id="spr-B")
        _write_task(tmp_data, t1)
        _write_task(tmp_data, t2)

        result = mgr.load_sprint_tasks("spr-A")
        assert len(result) == 1
        assert result[0].id == "pt-001"

    def test_empty_when_no_tasks(self, mgr: PoolTaskManager) -> None:
        result = mgr.load_sprint_tasks("spr-nobody")
        assert result == []

    def test_returns_all_tasks_for_sprint(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        for i in range(5):
            _write_task(tmp_data, _make_task(f"pt-{i:03d}", sprint_id="spr-full"))
        result = mgr.load_sprint_tasks("spr-full")
        assert len(result) == 5

    def test_ignores_malformed_json(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        bad = tmp_data / "pt-bad.json"
        bad.write_text("{not valid json}", encoding="utf-8")
        t = _make_task("pt-good", sprint_id="spr-X")
        _write_task(tmp_data, t)
        result = mgr.load_sprint_tasks("spr-X")
        assert len(result) == 1


# ---------------------------------------------------------------------------
# list_ready_tasks
# ---------------------------------------------------------------------------

class TestListReadyTasks:
    def test_returns_ready_tasks_only(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        ready = _make_task("pt-r1", status="ready")
        claimed = _make_task("pt-c1", status="claimed", claimed_by="agent-x",
                             file_scope=["src/other.py"])
        _write_task(tmp_data, ready)
        _write_task(tmp_data, claimed)

        result = mgr.list_ready_tasks("spr-test", "agent-y")
        ids = [t.id for t in result]
        assert "pt-r1" in ids
        assert "pt-c1" not in ids

    def test_excludes_file_scope_conflicts(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        active = _make_task("pt-active", status="claimed", claimed_by="agent-x",
                            file_scope=["shared/module.py"])
        conflict = _make_task("pt-conflict", status="ready",
                              file_scope=["shared/module.py"])
        _write_task(tmp_data, active)
        _write_task(tmp_data, conflict)

        result = mgr.list_ready_tasks("spr-test", "agent-y")
        assert all(t.id != "pt-conflict" for t in result)

    def test_sorted_by_priority(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        for i in range(3):
            t = _make_task(f"pt-p{i}", status="ready",
                           file_scope=[f"src/p{i}.py"])
            t.priority = 2 - i  # 2, 1, 0
            _write_task(tmp_data, t)
        result = mgr.list_ready_tasks("spr-test", "agent")
        priorities = [t.priority for t in result]
        assert priorities == sorted(priorities)


# ---------------------------------------------------------------------------
# claim_task
# ---------------------------------------------------------------------------

class TestClaimTask:
    def test_success(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        task = _make_task("pt-claim-ok", status="ready")
        _write_task(tmp_data, task)

        result = mgr.claim_task("pt-claim-ok", "agent-alpha")
        assert result is not None
        assert result.status == "claimed"
        assert result.claimedBy == "agent-alpha"

    def test_idempotent_failure_when_already_claimed(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-claimed-already", status="claimed",
                          claimed_by="agent-beta")
        _write_task(tmp_data, task)

        result = mgr.claim_task("pt-claimed-already", "agent-gamma")
        assert result is None  # cannot claim already-claimed task

    def test_failure_when_task_not_found(self, mgr: PoolTaskManager) -> None:
        result = mgr.claim_task("pt-nonexistent", "agent-x")
        assert result is None

    def test_file_scope_conflict_prevents_claim(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        held = _make_task("pt-holder", status="claimed", claimed_by="agent-one",
                          file_scope=["shared/critical.py"])
        newcomer = _make_task("pt-newcomer", status="ready",
                              file_scope=["shared/critical.py"])
        _write_task(tmp_data, held)
        _write_task(tmp_data, newcomer)

        result = mgr.claim_task("pt-newcomer", "agent-two")
        assert result is None  # conflict prevents claim


# ---------------------------------------------------------------------------
# complete_task
# ---------------------------------------------------------------------------

class TestCompleteTask:
    def test_success(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        task = _make_task("pt-done", status="claimed", claimed_by="agent-ok")
        _write_task(tmp_data, task)
        long_output = "Implemented all acceptance criteria. All tests pass. " * 2

        result = mgr.complete_task("pt-done", "agent-ok", long_output)
        assert result is True

        updated = mgr._load_task("pt-done")
        assert updated is not None
        assert updated.status == "completed"
        assert updated.output == long_output

    def test_failure_output_too_short(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-short", status="claimed", claimed_by="agent-ok")
        _write_task(tmp_data, task)

        result = mgr.complete_task("pt-short", "agent-ok", "too short")
        assert result is False

    def test_failure_wrong_agent(self, mgr: PoolTaskManager, tmp_data: Path) -> None:
        task = _make_task("pt-wrong", status="claimed", claimed_by="agent-owner")
        _write_task(tmp_data, task)
        long_output = "This output is long enough to pass the 50-char check. " * 2

        result = mgr.complete_task("pt-wrong", "agent-imposter", long_output)
        assert result is False

    def test_cascade_promotes_blocked_dependent(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        parent = _make_task("pt-parent", status="claimed", claimed_by="agent-x")
        child = _make_task("pt-child", status="blocked",
                           depends_on=["pt-parent"],
                           file_scope=["src/child.py"])
        _write_task(tmp_data, parent)
        _write_task(tmp_data, child)
        long_output = "Parent task completed with all criteria satisfied. " * 2

        mgr.complete_task("pt-parent", "agent-x", long_output)

        child_after = mgr._load_task("pt-child")
        assert child_after is not None
        assert child_after.status == "ready"


# ---------------------------------------------------------------------------
# fail_task
# ---------------------------------------------------------------------------

class TestFailTask:
    def test_increments_retry_count_and_resets_to_ready(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-fail1", status="claimed", claimed_by="agent-x")
        _write_task(tmp_data, task)

        result = mgr.fail_task("pt-fail1", "agent-x", "network timeout")
        assert result is True

        updated = mgr._load_task("pt-fail1")
        assert updated is not None
        assert updated.retryCount == 1
        assert updated.status == "ready"
        assert updated.claimedBy is None

    def test_max_retries_marks_permanently_failed(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        # Start at retryCount=2 so next fail pushes to 3 → permanent failure
        task = _make_task("pt-maxretry", status="claimed", claimed_by="agent-x",
                          retry_count=2)
        _write_task(tmp_data, task)

        result = mgr.fail_task("pt-maxretry", "agent-x", "keep failing")
        assert result is True

        updated = mgr._load_task("pt-maxretry")
        assert updated is not None
        assert updated.retryCount == 3
        assert updated.status == "failed"

    def test_failure_when_wrong_agent(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-owned", status="claimed", claimed_by="agent-true")
        _write_task(tmp_data, task)

        result = mgr.fail_task("pt-owned", "agent-fake", "oops")
        assert result is False

    def test_failure_when_task_not_found(self, mgr: PoolTaskManager) -> None:
        result = mgr.fail_task("pt-ghost", "agent-x", "reason")
        assert result is False


# ---------------------------------------------------------------------------
# update_heartbeat
# ---------------------------------------------------------------------------

class TestHeartbeat:
    def test_success_updates_timestamp(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-hb1", status="claimed", claimed_by="agent-hb")
        old_hb = task.lastHeartbeat
        _write_task(tmp_data, task)

        import time
        time.sleep(0.01)  # ensure clock advances

        result = mgr.update_heartbeat("pt-hb1", "agent-hb")
        assert result is True

        updated = mgr._load_task("pt-hb1")
        assert updated is not None
        assert updated.lastHeartbeat != old_hb

    def test_failure_wrong_agent(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-hb2", status="claimed", claimed_by="real-owner")
        _write_task(tmp_data, task)

        result = mgr.update_heartbeat("pt-hb2", "fake-agent")
        assert result is False

    def test_failure_task_not_found(self, mgr: PoolTaskManager) -> None:
        result = mgr.update_heartbeat("pt-nope", "agent-x")
        assert result is False


# ---------------------------------------------------------------------------
# get_task_file_scope
# ---------------------------------------------------------------------------

class TestGetFileScope:
    def test_returns_correct_file_scope(
        self, mgr: PoolTaskManager, tmp_data: Path
    ) -> None:
        task = _make_task("pt-fs1", file_scope=["a/b.py", "c/d.py"])
        _write_task(tmp_data, task)

        result = mgr.get_task_file_scope("pt-fs1")
        assert result == ["a/b.py", "c/d.py"]

    def test_returns_empty_for_missing_task(self, mgr: PoolTaskManager) -> None:
        result = mgr.get_task_file_scope("pt-missing")
        assert result == []
