#!/usr/bin/env python3
"""
Tests for ExitRetryManager — EXIT_RELIABILITY_V1

Covers:
  - Retry state machine: failure -> backoff -> retry -> success
  - Escalation: max attempts reached -> CRITICAL + force close
  - Escalation: max seconds reached -> CRITICAL + force close
  - Crash recovery: persist state -> restart -> resume retries
  - Backoff timing: exponential with cap
"""

import json
import os
import sys
import tempfile
import time
import pytest

sys.path.insert(0, '/opt/algotrendy')

from exit_retry_manager import ExitRetryManager, RetryAction, RetryState


class TestRetryStateMachine:
    """Test basic retry flow."""

    def _make_manager(self, max_attempts=5, max_seconds=300):
        tmp = tempfile.mktemp(suffix='.json')
        return ExitRetryManager(
            max_attempts=max_attempts,
            max_seconds=max_seconds,
            state_path=tmp,
        ), tmp

    def test_first_failure_returns_retry(self):
        rm, tmp = self._make_manager()
        action = rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        assert action == RetryAction.RETRY_LATER
        os.unlink(tmp)

    def test_retry_increments_count(self):
        rm, tmp = self._make_manager()
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        state = rm._retries["pos-1"]
        assert state.attempt_count == 2
        os.unlink(tmp)

    def test_success_clears_state(self):
        rm, tmp = self._make_manager()
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        assert "pos-1" in rm._retries
        rm.mark_success("pos-1")
        assert "pos-1" not in rm._retries
        os.unlink(tmp)


class TestEscalation:
    """Test escalation conditions."""

    def _make_manager(self, max_attempts=3, max_seconds=300):
        tmp = tempfile.mktemp(suffix='.json')
        return ExitRetryManager(
            max_attempts=max_attempts,
            max_seconds=max_seconds,
            state_path=tmp,
        ), tmp

    def test_max_attempts_escalation(self):
        rm, tmp = self._make_manager(max_attempts=3)
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        action = rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        assert action == RetryAction.ESCALATE
        assert rm._retries["pos-1"].escalated is True
        os.unlink(tmp)

    def test_max_seconds_escalation(self):
        rm, tmp = self._make_manager(max_attempts=100, max_seconds=0)
        # max_seconds=0 means escalate immediately on first failure
        action = rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        # First attempt: elapsed is ~0, attempt_count=1 < 100
        # But elapsed >= max_seconds (0) triggers escalation
        # Actually need to wait for the condition to trigger
        # Let's just check the first failure at max_seconds=0
        # The first failure has elapsed=0 which equals max_seconds=0
        assert action == RetryAction.ESCALATE
        os.unlink(tmp)

    def test_escalated_not_in_pending(self):
        rm, tmp = self._make_manager(max_attempts=1)
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        pending = rm.get_pending_retries()
        assert len(pending) == 0  # Escalated, not pending
        os.unlink(tmp)


class TestCrashRecovery:
    """Test state persistence and recovery."""

    def test_persist_and_reload(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm1 = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)
        rm1.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        rm1.record_failure("pos-2", "MNQ", "BUY", 2.0, "TP")

        # Create new manager from same file
        rm2 = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)
        assert "pos-1" in rm2._retries
        assert "pos-2" in rm2._retries
        assert rm2._retries["pos-1"].symbol == "MES"
        assert rm2._retries["pos-2"].symbol == "MNQ"
        os.unlink(tmp)

    def test_recovered_state_preserves_counts(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm1 = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)
        rm1.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        rm1.record_failure("pos-1", "MES", "SELL", 1.0, "SL")

        rm2 = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)
        assert rm2._retries["pos-1"].attempt_count == 2
        os.unlink(tmp)


class TestBackoffTiming:
    """Test exponential backoff with cap."""

    def test_backoff_increases(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)

        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        t1 = rm._retries["pos-1"].next_retry_utc

        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        t2 = rm._retries["pos-1"].next_retry_utc

        # Second backoff should be larger than first
        # Backoff 1: 2^1 = 2s, Backoff 2: 2^2 = 4s
        assert t2 > t1
        os.unlink(tmp)

    def test_backoff_capped_at_30(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm = ExitRetryManager(max_attempts=20, max_seconds=3600, state_path=tmp)

        # Push attempt count high enough for cap
        for i in range(6):
            rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")

        state = rm._retries["pos-1"]
        now = time.time()
        # next_retry should be at most 30s from now (with some tolerance)
        assert state.next_retry_utc <= now + 31.0
        os.unlink(tmp)


class TestMetrics:
    """Test metrics accessors."""

    def test_active_count(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)
        assert rm.get_active_count() == 0

        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        assert rm.get_active_count() == 1

        rm.mark_success("pos-1")
        assert rm.get_active_count() == 0
        os.unlink(tmp)

    def test_total_retries(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm = ExitRetryManager(max_attempts=10, max_seconds=300, state_path=tmp)
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        assert rm.get_total_retries() == 2
        os.unlink(tmp)

    def test_total_escalations(self):
        tmp = tempfile.mktemp(suffix='.json')
        rm = ExitRetryManager(max_attempts=1, max_seconds=300, state_path=tmp)
        rm.record_failure("pos-1", "MES", "SELL", 1.0, "SL")
        assert rm.get_total_escalations() == 1
        os.unlink(tmp)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
