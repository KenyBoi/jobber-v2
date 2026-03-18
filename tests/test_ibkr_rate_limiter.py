"""Tests for IBKRRateLimiter.

Tests cover:
- Basic 20ms minimum spacing between messages
- Concurrent access from multiple threads (no violations)
- record_message() updates timestamp without waiting
- message_count increments correctly
- Custom min_spacing_ms configuration
- Edge cases: zero spacing, negative spacing (ValueError)
- reset() clears state
- last_message_time property accuracy

All tests use real timing (time.monotonic) -- no mocks needed since
IBKRRateLimiter is a pure-Python module with no external dependencies.
"""

import threading
import time

import pytest

from brokers.ibkr.rate_limiter import IBKRRateLimiter, MIN_SPACING_MS


# ---------------------------------------------------------------------------
# Basic spacing tests
# ---------------------------------------------------------------------------

class TestBasicSpacing:
    """Verify that wait_for_slot() enforces minimum spacing."""

    def test_first_call_does_not_block(self) -> None:
        """First call should return immediately (no prior message)."""
        limiter = IBKRRateLimiter()
        sleep_duration = limiter.wait_for_slot()
        # First call: _last_message_time is 0.0, so elapsed is huge
        # -- no sleep needed
        assert sleep_duration == 0.0

    def test_rapid_calls_enforce_spacing(self) -> None:
        """Two rapid calls should have at least MIN_SPACING_MS between them."""
        limiter = IBKRRateLimiter()

        limiter.wait_for_slot()
        t1 = time.monotonic()

        limiter.wait_for_slot()
        t2 = time.monotonic()

        elapsed_ms = (t2 - t1) * 1000.0
        # Allow 1ms tolerance for OS scheduling jitter
        assert elapsed_ms >= (MIN_SPACING_MS - 1.0), (
            f"Elapsed {elapsed_ms:.2f}ms < required {MIN_SPACING_MS}ms"
        )

    def test_no_blocking_when_spacing_already_met(self) -> None:
        """If enough time has passed, wait_for_slot() should not sleep."""
        limiter = IBKRRateLimiter(min_spacing_ms=10.0)

        limiter.wait_for_slot()
        # Sleep longer than the spacing requirement
        time.sleep(0.020)  # 20ms > 10ms required

        sleep_duration = limiter.wait_for_slot()
        assert sleep_duration == 0.0

    def test_custom_spacing_value(self) -> None:
        """Custom min_spacing_ms should be respected."""
        custom_ms = 50.0
        limiter = IBKRRateLimiter(min_spacing_ms=custom_ms)

        limiter.wait_for_slot()
        t1 = time.monotonic()

        limiter.wait_for_slot()
        t2 = time.monotonic()

        elapsed_ms = (t2 - t1) * 1000.0
        assert elapsed_ms >= (custom_ms - 1.0), (
            f"Elapsed {elapsed_ms:.2f}ms < required {custom_ms}ms"
        )

    def test_three_consecutive_calls_maintain_spacing(self) -> None:
        """Three rapid calls should each maintain the minimum spacing."""
        limiter = IBKRRateLimiter()
        timestamps: list[float] = []

        for _ in range(3):
            limiter.wait_for_slot()
            timestamps.append(time.monotonic())

        for i in range(1, len(timestamps)):
            gap_ms = (timestamps[i] - timestamps[i - 1]) * 1000.0
            assert gap_ms >= (MIN_SPACING_MS - 1.0), (
                f"Gap {i}: {gap_ms:.2f}ms < required {MIN_SPACING_MS}ms"
            )


# ---------------------------------------------------------------------------
# Concurrent access tests
# ---------------------------------------------------------------------------

class TestConcurrentAccess:
    """Verify thread safety under concurrent load."""

    def test_concurrent_threads_no_spacing_violations(self) -> None:
        """Multiple threads calling wait_for_slot() must not violate spacing.

        This is the primary acceptance test: concurrent access must
        demonstrate that no two messages are sent closer than 20ms apart.
        """
        limiter = IBKRRateLimiter()
        num_threads = 5
        calls_per_thread = 4
        timestamps: list[float] = []
        timestamps_lock = threading.Lock()
        errors: list[str] = []

        def worker() -> None:
            for _ in range(calls_per_thread):
                try:
                    limiter.wait_for_slot()
                    t = time.monotonic()
                    with timestamps_lock:
                        timestamps.append(t)
                except (RuntimeError, ValueError) as e:
                    with timestamps_lock:
                        errors.append(str(e))

        threads = [
            threading.Thread(target=worker, name=f"worker-{i}")
            for i in range(num_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert not errors, f"Errors during concurrent test: {errors}"

        # Sort timestamps and verify all gaps >= MIN_SPACING_MS
        timestamps.sort()
        total_messages = num_threads * calls_per_thread
        assert len(timestamps) == total_messages, (
            f"Expected {total_messages} timestamps, got {len(timestamps)}"
        )

        violations: list[str] = []
        for i in range(1, len(timestamps)):
            gap_ms = (timestamps[i] - timestamps[i - 1]) * 1000.0
            # Use 2ms tolerance for OS scheduling jitter
            if gap_ms < (MIN_SPACING_MS - 2.0):
                violations.append(
                    f"Gap {i}: {gap_ms:.2f}ms < {MIN_SPACING_MS}ms floor"
                )

        assert not violations, (
            f"Spacing violations found:\n" + "\n".join(violations)
        )

    def test_concurrent_message_count_accurate(self) -> None:
        """message_count must equal total calls across all threads."""
        limiter = IBKRRateLimiter(min_spacing_ms=5.0)  # Faster for test
        num_threads = 4
        calls_per_thread = 3

        def worker() -> None:
            for _ in range(calls_per_thread):
                limiter.wait_for_slot()

        threads = [
            threading.Thread(target=worker) for _ in range(num_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert limiter.message_count == num_threads * calls_per_thread

    def test_concurrent_mixed_wait_and_record(self) -> None:
        """Mix of wait_for_slot() and record_message() under concurrency."""
        limiter = IBKRRateLimiter(min_spacing_ms=5.0)  # Faster for test
        total_ops = 0
        total_ops_lock = threading.Lock()

        def waiter() -> None:
            nonlocal total_ops
            for _ in range(3):
                limiter.wait_for_slot()
                with total_ops_lock:
                    total_ops += 1

        def recorder() -> None:
            nonlocal total_ops
            for _ in range(3):
                limiter.record_message()
                with total_ops_lock:
                    total_ops += 1
                time.sleep(0.005)

        threads = [
            threading.Thread(target=waiter),
            threading.Thread(target=waiter),
            threading.Thread(target=recorder),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        # 2 waiters * 3 + 1 recorder * 3 = 9 total operations
        assert total_ops == 9
        assert limiter.message_count == 9


# ---------------------------------------------------------------------------
# record_message() tests
# ---------------------------------------------------------------------------

class TestRecordMessage:
    """Verify record_message() behavior."""

    def test_record_message_updates_timestamp(self) -> None:
        """record_message() should update last_message_time."""
        limiter = IBKRRateLimiter()

        before = limiter.last_message_time
        assert before == 0.0  # Initial state

        limiter.record_message()
        after = limiter.last_message_time

        assert after > before

    def test_record_message_increments_count(self) -> None:
        """record_message() should increment message_count."""
        limiter = IBKRRateLimiter()
        assert limiter.message_count == 0

        limiter.record_message()
        assert limiter.message_count == 1

        limiter.record_message()
        assert limiter.message_count == 2

    def test_record_message_affects_next_wait(self) -> None:
        """After record_message(), the next wait_for_slot() respects spacing."""
        limiter = IBKRRateLimiter()

        limiter.record_message()
        t_record = time.monotonic()

        limiter.wait_for_slot()
        t_after = time.monotonic()

        elapsed_ms = (t_after - t_record) * 1000.0
        # Should have waited at least ~MIN_SPACING_MS since record_message
        assert elapsed_ms >= (MIN_SPACING_MS - 2.0), (
            f"Elapsed {elapsed_ms:.2f}ms < required {MIN_SPACING_MS}ms"
        )


# ---------------------------------------------------------------------------
# Properties and configuration tests
# ---------------------------------------------------------------------------

class TestProperties:
    """Verify property accessors and configuration."""

    def test_default_min_spacing(self) -> None:
        """Default min_spacing_ms should match MIN_SPACING_MS constant."""
        limiter = IBKRRateLimiter()
        assert limiter.min_spacing_ms == MIN_SPACING_MS

    def test_custom_min_spacing(self) -> None:
        """Custom min_spacing_ms should be stored correctly."""
        limiter = IBKRRateLimiter(min_spacing_ms=42.0)
        assert limiter.min_spacing_ms == 42.0

    def test_zero_spacing_allowed(self) -> None:
        """min_spacing_ms=0 should be valid (no throttling)."""
        limiter = IBKRRateLimiter(min_spacing_ms=0.0)
        assert limiter.min_spacing_ms == 0.0

        # Two rapid calls should both return 0 sleep
        sleep1 = limiter.wait_for_slot()
        sleep2 = limiter.wait_for_slot()
        assert sleep1 == 0.0
        assert sleep2 == 0.0

    def test_negative_spacing_raises_value_error(self) -> None:
        """Negative min_spacing_ms should raise ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            IBKRRateLimiter(min_spacing_ms=-1.0)

    def test_initial_message_count_is_zero(self) -> None:
        """Initial message_count should be 0."""
        limiter = IBKRRateLimiter()
        assert limiter.message_count == 0

    def test_initial_last_message_time_is_zero(self) -> None:
        """Initial last_message_time should be 0.0."""
        limiter = IBKRRateLimiter()
        assert limiter.last_message_time == 0.0


# ---------------------------------------------------------------------------
# Reset test
# ---------------------------------------------------------------------------

class TestReset:
    """Verify reset() clears state."""

    def test_reset_clears_count_and_timestamp(self) -> None:
        """reset() should set message_count=0 and last_message_time=0."""
        limiter = IBKRRateLimiter()

        limiter.wait_for_slot()
        limiter.wait_for_slot()
        assert limiter.message_count == 2
        assert limiter.last_message_time > 0.0

        limiter.reset()
        assert limiter.message_count == 0
        assert limiter.last_message_time == 0.0

    def test_reset_allows_immediate_next_call(self) -> None:
        """After reset(), next wait_for_slot() should not block."""
        limiter = IBKRRateLimiter()

        limiter.wait_for_slot()
        limiter.reset()

        sleep_duration = limiter.wait_for_slot()
        assert sleep_duration == 0.0
