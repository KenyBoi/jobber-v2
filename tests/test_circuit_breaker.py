#!/usr/bin/env python3
"""
Unit Tests for Circuit Breaker Pattern

Tests all state transitions, failure thresholds, timeout recovery, and thread safety.
"""

import pytest
import time
import threading
from datetime import datetime, timedelta

from circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    CircuitBreakerOpenError,
)


class TestCircuitBreakerBasics:
    """Test basic circuit breaker initialization and state."""

    def test_initialization(self):
        """Test circuit breaker initializes in CLOSED state."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0
        assert breaker.failure_threshold == 5
        assert breaker.timeout_seconds == 30

    def test_successful_call_closed_state(self):
        """Test successful calls in CLOSED state."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def successful_operation():
            return "success"

        result = breaker.call(successful_operation)

        assert result == "success"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0


class TestFailureThreshold:
    """Test failure threshold and CLOSED → OPEN transition."""

    def test_single_failure_stays_closed(self):
        """Test single failure doesn't open circuit."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        with pytest.raises(Exception, match="Broker error"):
            breaker.call(failing_operation)

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 1

    def test_threshold_minus_one_stays_closed(self):
        """Test 4 failures (threshold - 1) keeps circuit CLOSED."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        # 4 failures
        for i in range(4):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 4

    def test_threshold_reached_opens_circuit(self):
        """Test 5 consecutive failures opens circuit."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        # 5 failures
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN
        assert breaker.failure_count == 5

    def test_success_resets_failure_count(self):
        """Test success resets failure count in CLOSED state."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        def successful_operation():
            return "success"

        # 3 failures
        for i in range(3):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.failure_count == 3

        # Success resets count
        result = breaker.call(successful_operation)

        assert result == "success"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0


class TestOpenState:
    """Test circuit breaker behavior in OPEN state."""

    def test_open_state_rejects_requests(self):
        """Test OPEN state immediately rejects all requests."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        # Trigger 5 failures to open circuit
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Next request should be rejected immediately (no call to function)
        call_count = 0

        def tracked_operation():
            nonlocal call_count
            call_count += 1
            return "should not execute"

        with pytest.raises(CircuitBreakerOpenError, match="circuit breaker is OPEN"):
            breaker.call(tracked_operation)

        # Function was never called (request rejected before execution)
        assert call_count == 0
        assert breaker.state == CircuitState.OPEN

    def test_open_state_timeout_transitions_to_half_open(self):
        """Test OPEN → HALF_OPEN transition after timeout."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=1)  # 1s timeout

        def failing_operation():
            raise Exception("Broker error")

        # Trigger 5 failures to open circuit
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Wait for timeout
        time.sleep(1.1)

        # Next call should transition to HALF_OPEN and attempt
        def successful_operation():
            return "success"

        result = breaker.call(successful_operation)

        assert result == "success"
        # After successful test request, should be CLOSED
        assert breaker.state == CircuitState.CLOSED


class TestHalfOpenState:
    """Test circuit breaker behavior in HALF_OPEN state."""

    def test_half_open_success_closes_circuit(self):
        """Test HALF_OPEN → CLOSED on successful test request."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=1)

        def failing_operation():
            raise Exception("Broker error")

        def successful_operation():
            return "recovered"

        # Open circuit
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Wait for timeout
        time.sleep(1.1)

        # Test request succeeds → CLOSED
        result = breaker.call(successful_operation)

        assert result == "recovered"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

    def test_half_open_failure_reopens_circuit(self):
        """Test HALF_OPEN → OPEN on failed test request."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=1)

        def failing_operation():
            raise Exception("Broker error")

        # Open circuit
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Wait for timeout
        time.sleep(1.1)

        # Test request fails → back to OPEN
        with pytest.raises(Exception):
            breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Next request should be rejected immediately (still in timeout)
        with pytest.raises(CircuitBreakerOpenError):
            breaker.call(failing_operation)


class TestManualReset:
    """Test manual circuit breaker reset."""

    def test_manual_reset_from_open(self):
        """Test manual reset clears OPEN state."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        # Open circuit
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Manual reset
        breaker.reset()

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

        # Should accept requests now
        def successful_operation():
            return "success"

        result = breaker.call(successful_operation)
        assert result == "success"

    def test_manual_reset_from_closed(self):
        """Test manual reset from CLOSED state (no-op)."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        # 3 failures
        for i in range(3):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.failure_count == 3

        # Manual reset clears count
        breaker.reset()

        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0


class TestStatusMonitoring:
    """Test circuit breaker status reporting."""

    def test_get_status(self):
        """Test get_status returns complete state."""
        breaker = CircuitBreaker(
            failure_threshold=5,
            timeout_seconds=30,
            name="TestBreaker"
        )

        status = breaker.get_status()

        assert status["name"] == "TestBreaker"
        assert status["state"] == "CLOSED"
        assert status["failure_count"] == 0
        assert status["failure_threshold"] == 5
        assert status["timeout_seconds"] == 30
        assert status["last_failure_time"] is None
        assert "last_state_change" in status
        assert "seconds_in_current_state" in status

    def test_get_status_after_failures(self):
        """Test get_status includes failure info."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=30)

        def failing_operation():
            raise Exception("Broker error")

        # 3 failures
        for i in range(3):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        status = breaker.get_status()

        assert status["state"] == "CLOSED"
        assert status["failure_count"] == 3
        assert status["last_failure_time"] is not None


class TestThreadSafety:
    """Test circuit breaker thread safety."""

    def test_concurrent_calls(self):
        """Test concurrent calls maintain consistent state."""
        breaker = CircuitBreaker(failure_threshold=10, timeout_seconds=30)

        call_count = 0
        success_count = 0
        failure_count = 0
        lock = threading.Lock()

        def operation():
            nonlocal call_count, success_count, failure_count

            with lock:
                call_count += 1
                # Fail every 5th call
                should_fail = (call_count % 5 == 0)

            if should_fail:
                raise Exception("Simulated failure")
            return "success"

        def worker():
            nonlocal success_count, failure_count

            for _ in range(20):
                try:
                    result = breaker.call(operation)
                    with lock:
                        success_count += 1
                except CircuitBreakerOpenError:
                    # Circuit is open
                    with lock:
                        failure_count += 1
                except Exception as e:
                    # Operation failed (e.g., simulated failure)
                    with lock:
                        failure_count += 1

        # Run 10 threads concurrently
        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Circuit breaker state should be consistent
        assert breaker.state in [CircuitState.CLOSED, CircuitState.OPEN, CircuitState.HALF_OPEN]
        assert breaker.failure_count >= 0
        assert call_count == success_count + failure_count


class TestIntegrationScenarios:
    """Test end-to-end scenarios."""

    def test_full_cycle_closed_open_half_open_closed(self):
        """Test complete state cycle."""
        breaker = CircuitBreaker(failure_threshold=3, timeout_seconds=1)

        def failing_operation():
            raise Exception("Broker degraded")

        def successful_operation():
            return "broker recovered"

        # Start CLOSED
        assert breaker.state == CircuitState.CLOSED

        # 3 failures → OPEN
        for i in range(3):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        assert breaker.state == CircuitState.OPEN

        # Immediate retry rejected
        with pytest.raises(CircuitBreakerOpenError):
            breaker.call(successful_operation)

        # Wait for timeout
        time.sleep(1.1)

        # Test request succeeds → CLOSED
        result = breaker.call(successful_operation)

        assert result == "broker recovered"
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

    def test_rapid_failures_then_recovery(self):
        """Test rapid failure scenario with recovery."""
        breaker = CircuitBreaker(failure_threshold=5, timeout_seconds=1)

        def failing_operation():
            raise Exception("API timeout")

        def successful_operation():
            return "success"

        # Rapid failures
        for i in range(5):
            with pytest.raises(Exception):
                breaker.call(failing_operation)

        # Circuit OPEN
        assert breaker.state == CircuitState.OPEN

        # Multiple rejected requests
        for i in range(3):
            with pytest.raises(CircuitBreakerOpenError):
                breaker.call(successful_operation)

        # Still OPEN
        assert breaker.state == CircuitState.OPEN

        # Wait and recover
        time.sleep(1.1)
        result = breaker.call(successful_operation)

        assert result == "success"
        assert breaker.state == CircuitState.CLOSED
